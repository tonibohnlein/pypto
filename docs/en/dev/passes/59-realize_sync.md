# RealizeSync (experimental)

For the current design contracts and their relationship to the synchronization draft and RFC #3375, see [Single-core AutoSync architecture](../ir/53-local-autosync-architecture.md).

This optional pass tries PyPTO synchronization after storage lowering. Default
compilation continues to delegate synchronization to PTOAS.

```python
from pypto import passes

# Explicit caller promise: distinct GM arguments denote disjoint allocations.
with passes.PassContext([], enable_pypto_autosync=True,
                        autosync_disjoint_gm=True):
    compiled = kernel.compile(a, b, c, config=config)

# Turn PyPTO's pass off; PTOAS still handles synchronization.
with passes.PassContext([], enable_pypto_autosync=False):
    baseline = kernel.compile(a, b, c, config=config)
```

For ordinary leaves, PyPTO shares candidate construction with `InsertSync`, logical token
simplification and verification with `OptimizeSync`, and actual-token lowering with `LowerSync`.
The route requires physically placed Buffer IR for qualified AIC matmul and AIV Vec fragments
using manual A2/A3 macro variants. Missing placement,
target, access, control, endpoint or resource qualifications
leave the **original kernel body** for PTOAS. This delegation does not promise
that PTOAS supports every input; its failures still propagate. Internal compiler
errors are not converted into fallback. Verification of insertion-owned logical output preserves this boundary:
malformed generated tokens raise an internal compiler error. Standalone malformed
user tokens continue to report validation errors. The retained-analysis research APIs
remain strict and report qualification failures directly. The former direct
mathematics-to-physical APIs remain explicit audit tools; production never uses
them to bypass a token-export refusal. Preexisting logical synchronization and
already-owned physical plans are rejected before any eligibility/delegation
exit. Use standalone `LowerSync` for existing token IR.

Both GM alias policies try exact demand first on ordinary placed leaves.
The disjoint option supplies a caller promise. Without it, the compiler uses
separation proved across every caller and otherwise permits the tensor bases
to overlap. Within each formal, accesses retain their original offsets.
Across possibly overlapping formals, every cross-formal pair with a writer
must be safe for an unknown relative base displacement. The exact reducer
computes the order required of **one unconditional schedule** across these
placements. A particular disjoint launch can require fewer dependencies.

The importer adds an analysis-only domain for each potentially aliased written
formal. Its own writes use their usual coordinates. An access to a different
possibly overlapping formal reads the entire domain. This captures both
read/write directions and write/write conflicts without ordering disjoint
windows of the same formal or making two reads conflict. These domains do
not describe physical allocations. Analysis, logical export, physical binding and ownership can each refuse a candidate.
Successful exact analysis remains available to the diagnostic caller if a later stage refuses.
`InsertSync` returns the first exportable candidate. `RealizeSync` starts with that same candidate
and tries to bind it. The `conservative_prefix` policy permits trying another exact projection
or a conservative prefix candidate after refusal. If every candidate fails, the delegation reason
identifies the first failed stage. When binding or ownership refuses a candidate and a later
candidate acquires ownership, `autosync_recovery` identifies the failed attempt and selected replacement.

Local synchronization planning collects caller evidence after any
orchestration preparation. Logical insertion preserves the prepared call
graph, signatures, scalar definitions and payload control, so its own
lowering can reuse that evidence. Standalone `LowerSync` re-establishes it
from its current Program, including serialized or edited tokens. A later failure
publishes no intermediate token IR.

Before dependency analysis, both ordinary-leaf entry points can select an explicit FP32 Mode1
workspace for one A2/A3 row broadcast per function. The selection requires two
consecutive broadcasts with disjoint results and no conflicting payload accesses,
followed immediately by a native vector operation consuming both results.
The workspace occupies a proved free span of ordinary vector storage, below
the native reserved region. The effect model and native emitter consume the
same placed operand. If the workspace variant cannot export logical tokens, both entry points may retry the original
implementation. `RealizeSync` may also retry it after binding or ownership refuses. Standalone
`LowerSync` preserves the native variant
already specified by the supplied token and Buffer IR.

Caller-range recovery retains qualified SSA definitions and scoped integer
comparisons through the existing arithmetic analyzer. Correlated expressions
can therefore establish a numeric bound without losing their shared operands.
Every original intermediate must first pass its machine-width checks; algebraic
cancellation cannot repair an earlier overflow. Branch-local evidence does not
escape its arm, and an unqualified caller invalidates a joined parameter bound.
For dense rank-two GM loads and stores in ordinary Buffer leaves, the conservative
planner also queries the scalar offset facts shared with NZ and MX lowering.
For example, FP32 column offsets of 0 and 32 both start on a 32-byte boundary,
although the interval between them includes unaligned values. The footprint
resolver uses this fact only after checking capacity, row pitch and transfer size.
A staged regional plan records the bounds of its scalar parameters and launch
index, including singleton bounds. When a computed offset depends on caller
alignment, it also records the required divisor of the corresponding scalar
parameter. Standalone `LowerSync` rechecks these requirements against the
current program.

A successful attempt publishes its complete body and the boolean
`pypto_autosync=True` attribute. With per-function ownership, the compiler runs
PTOAS with insertion enabled. PTOAS skips each function containing explicit
SET/WAIT or record/wait events and can still insert synchronization in other
functions in the same module. A candidate with only barriers or no commands
delegates the original body because PTOAS requires a flag event for this skip.
Existing user synchronization on this route follows the same PTOAS rule.

On A2/A3, a qualified mixed AIC/AIV unit can use the ordinary exact analyzer
at each endpoint when its authored GM events enclose the local workload.
Both endpoints must have placed Buffer IR and qualify under the same caller
evidence. Setup, entry waits and exit publications retain their original
operands and cuts. Both the exact policy and `conservative_prefix` try this
composition. Whole-unit ownership requires successful planning for both endpoints.

With `conservative_prefix`, the planner can also handle authored GM protocols
with internal cuts and managed GM FIFO endpoints. The FIFO route retains native
transport and verifies local readiness and release ordering in Buffer IR or
through qualified Functional IR borrows. A unit that exhausts its permitted
routes delegates both endpoints to one PTOAS invocation. Standalone passes
expose `require_whole_module=True` to require ownership of every local Buffer domain.

For FIFO endpoints, the planner checks the actual arguments at every
launch. It gives a GM operand its own alias class when each launch binds it to a
fresh allocation distinct from the endpoint's other GM operands. Other operands
share a may-alias class. A transfer can wait for the producer of its local
operand while later independent payloads on that producer pipe remain in flight.
The wait stays at the authored transfer cut. After reselecting services, the
planner verifies that no intervening producer acquires from the destination
before that wait. FP32 row sum, maximum and minimum use the A2/A3 vector
implementation with explicit scratch. Their integer implementations reserve
private vector/scalar events.

When a FIFO endpoint contains conditional work and an authored hard MIX
`syncall` between work loops, the structured planner checks that all FIFO
borrows have closed at that cut. The A2/A3 rendezvous drains the preceding
local payloads. The next receive continues from the current ring position.
The local planner tracks accesses issued after the rendezvous separately.

For whole-unit ownership, the compiler checks that every emitted domain,
including linked peers, has complete ownership and that there are no generated
helpers. Qualified empty and barrier-only plans can participate. The backend
validates `ptoas/<unit>.sync.json` against the emitted PTO before compiling the
unit with `--enable-insert-sync=false`. Keep the PTO and its manifest together
for an ownership-aware rebuild. Editing the emitted PTO requires a fresh IR
compile to establish ownership again.

### Emitted ownership audit

With PTOAS 0.79 on A3, the empty default and whole-unit fixtures emitted the same
body. The automatic fill-to-abs fixture delegated, and PTOAS supplied one
`PIPE_V` barrier and the invocation tail. Staged lowering preserved its one
`PIPE_V` cut and produced the same native sequence. An authored barrier between
two independent fills stayed at its original cut. PTOAS inserted a second
`PIPE_V` before the dependent abs. These two barriers protect different cuts.
An explicit whole-unit request on those manually supplied tokens emits only
their ordering and the invocation drain. The author remains responsible for
the missing fill-to-abs dependency in that control.

For a verified whole-unit barrier plan, forcing PTOAS insertion on adds a
second terminal drain after PyPTO’s `PIPE_ALL`. The ordinary flag-bearing AIC
body is byte-identical with insertion on and off. Its local route is PyPTO and
its manifest records that PTOAS insertion remains enabled for the unit. In a
mixed-owner unit, the AIC body keeps its commands while the other body receives
the missing barrier and tail. A partial whole-unit claim refuses before PTOAS.
The emitted A5 SIMT control inventories the reachable device helper and its
generated artifact, so it uses downstream insertion. Removing the first-line
ownership comment at fixed compiler flags leaves native code byte-identical,
while a paired debug rebuild rejects the changed source hash.

The owned managed FIFO and authored GM units compiled with insertion disabled
and retained their native transport, synchronization cuts and local prerequisites.
The managed FIFO planner checks local storage and release obligations. The
paired ready/credit progress check is a diagnostic. Both the depth-one ring
and mismatched rendezvous controls compiled with local ownership although this
diagnostic reported blocked progress. Global progress of authored communication
remains the programmer’s responsibility.

For a future automatic complete-unit route, carry the result of the final local
coverage, event-resource and exit checks to unit construction, with the target,
placement and proof source. Bind ownership to the complete emitted-domain and
helper inventory and the emitted PTO digest. A complete automatic proof can
then select the existing whole-unit PTOAS option without counting literal
events. Keep the explicit manual-token contract distinct from automatic
storage coverage. Partial units retain per-function routing unless the
backend can select qualified owners for all emitted bodies independently.
[Ownership tests](../../../../tests/ut/ir/transforms/test_whole_module_sync_ownership.py)

For an opted-in compilation, `report/autosync.json` records each attempted
kernel's selected planning route (`pypto` or `ptoas`) and reason. The unit
manifest records the downstream insertion policy. External-source,
builtin-template and runtime-bound functions retain external ownership and
are omitted from the planning report. Preserve owned IR bodies and their
compiler-generated attributes. Reapplying the pass to an owned plan is refused.

The per-kernel report records the physical planner in `local_planner` and marks its local proof as `verified` when the pass retained that evidence. A mixed unit can have a verified endpoint and still delegate both original bodies to PTOAS. In that case `ownership_refusal` gives the reason for delegation. A null planner with `local_proof_status: unreported` means no verified local planner was recorded, including when an invocation check ran before local planning. These fields are diagnostic.

The toggle and disjointness contract are part of JIT cache identity. Dumping and
profiling preserve them. A `PassManager` cannot change either after construction.
Allocation algorithms are unchanged. This interface does not expose an unsafe
synchronization-free execution mode.

The qualified [physical construction](../ir/15-physical-demand-realization.md)
establishes modeled payload order, matching and legal directional reuse. It
assumes fresh invocation entry and closes notifications. Public `RealizeSync`
and `LowerSync` additionally emit an explicit A2/A3 `system.bar_all` before
return when taking whole-kernel ownership. This replaces the terminal completion
that would otherwise be supplied by PTOAS; notification closure alone is not
sufficient. Unsupported exits refuse ownership transactionally. Internal child
lowering still permits pending payloads and does not insert a child-exit drain.
Native instruction and runtime behavior remain separate device qualifications;
performance comparisons must use the same invocation-boundary policy.

## Managed table reuse across dispatches

On A2/A3 TensorMap-and-ring-buffer, an AUTO orchestration loop can carry the
completion of a private table's reader into its next overwrite. The compiler
requires a directly used fresh allocation, a native writer that can complete
independently, and a dispatch that reads the table through a qualified cached
scalar operation. The storage must stay private across any enclosing parallel
visits. An already proved pair of completion orders keeps its original task
graph.

The writer publishes through its native GM store before the reader can pick
up its dispatch and invalidate the cache. The compiler adds the writer's
TaskId to the reader's dependencies and clears the writer's optional early
resolve hint. A doorbell can hold execution after an early pickup, so a
dependence that gates execution alone does not certify the pickup invalidation.
The next writer waits on the last writer and the last active reader. The
loop starts with invalid TaskIds and preserves the last reader when a branch
skips its launch. This maintains the same physical storage across visits and
protects it even if the local kernel uses downstream synchronization.

Manual scopes and publisher bodies with authored communication remain
outside the rewrite. The occurrence proof uses the emitted scalar TaskId
dependencies for the table. An unrelated array contributes no ordering
evidence to that proof. The original authored dependency arrays still reach
the runtime.
[Dispatch lifetime controls](../../../../tests/ut/ir/transforms/test_partial_attention_table_lifetime.py)

## Explicit conservative-prefix policy

`autosync_policy="exact"` remains the default. A separate explicit request can
use qualified operation effects without exact occurrence counts or GM selectors:

```python
with passes.PassContext([], enable_pypto_autosync=True,
                        autosync_policy="conservative_prefix"):
    compiled = kernel.compile(a, b, c, config=config)
```

This route uses whole-memory-space read/write enclosures: distinct GM roots may
overlap, and local slots/views share their physical memory-space class. Original
access-validity preconditions still apply. Branches union may-access facts;
loops retain zero-trip and backedge facts without unfolding trip counts. No
possible write kills older obligations. Unsupported effects, scalar-memory
readiness and compound transport still refuse transactionally.

For an ordinary placed Buffer leaf, the conservative planner checks the tensor
arguments at every orchestration call, including calls through a positional SPMD
wrapper. A formal gets its own GM conflict domain when all calls establish a
known origin separate from every other participating tensor. A fresh allocation
can establish this locally. A caller can also guarantee disjointness for
specific pairs of external entry tensor parameters. For example,
`pl.func_attr({"gm_disjoint_pairs": [0, 2, 1, 2]})` on the orchestration entry
promises that tensor 2 occupies bytes disjoint from tensors 0 and 1 during
the invocation. Tensors 0 and 1 may still overlap. The indices follow the
entry parameter list, starting at zero. Each view and each actual argument at
each call must trace to an origin covered by the proof. A cached scalar read
can use the pair that separates it from a possible writer. Repeated writes to
the same storage still require ordering and publication evidence.

A generated single-chip orchestration checks these pairs before submitting any
tasks. It compares checked half-open byte ranges in one resolved address space
on the dispatch chip. The range includes the view offset and the last element
reachable by the declared strides. Overlapping bounds, missing storage, empty
geometry, overflow and incomparable address spaces reject the invocation. Two
adjacent ranges are allowed. PyPTO also checks original host tensor views and
live worker-owned views before packing the arguments, so separate staging
allocations cannot mask an overlapping caller output. The generated runtime
configuration preserves formal indices, including scalar positions and
supplied outputs, across reload. Recompile older specialized artifacts to get
these checks. A distributed HOST entry with selected pairs is refused because
its parameters do not have a single resolved chip address space.

Ordinary leaves can track up to eight possible allocation origins per
argument through branches and loop carries, including the zero-trip value.
Each alternative must satisfy the separation proof.
Managed FIFO and authored GM proofs require a single known origin. The
remaining known formals share a may-alias domain. Views retain their allocation
origin. A returned tensor has a known origin only when its
binding agrees across exits and the host calling convention can identify it
unambiguously. Missing caller evidence or an unknown actual keeps wildcard
aliasing. If distinct domains share a placed base, accesses to that base use
the wildcard as well. Staged logical IR records the formals the proof relies
on. Standalone `LowerSync` verifies them against its current callers before
allocating events.

A consumer normally waits for the current prefix of the source pipe. This can
delay storage reuse if an unrelated operation on that pipe follows the last
access to the storage. For a recurring overwrite in a sequential loop, the planner can
deliver completion immediately after the last conflicting access, while the
destination pipe is idle. It can refine an inner loop independently of its
enclosing row or work loop. It checks the fixed services on separate first
and recurring visits. If the first overwrite also needs work from before the
loop, a handoff at nonempty loop entry preserves that obligation.
The exit path matters too. An intervening destination payload, a relay that
would observe the new completion, or a native claim on the destination can
prevent the move. Physical lowering allocates the events and verifies reuse.

For qualified imported peer endpoints, a record can precede a contiguous
suffix of independent source-pipe operations while its wait stays with the
consuming operations. The debt check restores any later service that still
needs the displaced work. A qualified first loop visit can acquire a preheader
prefix under a guard built from already available values. The replay excludes
the displaced effects from that first acquire and keeps the original service
on later visits. Authored peer commands retain their original cuts, and
operations with native event claims end the candidate suffix. The original
schedule remains available if event allocation cannot realize the split.

After allocating an imported endpoint, the planner can place a local SET
on each arm of the preceding branch or at the preceding loop latch. A
branch-arm SET uses the receiving branch's predicate. A unit-stride latch
publishes only when the next iteration will execute its guarded receive.
Both forms preserve the WAIT cut and physical event ID. The planner checks
the crossed commands for event reuse and rechecks the fixed services with
the displaced payload effects excluded from the earlier prefix. If these
checks or Buffer validity fail, the endpoint uses its original allocation.

A storage overwrite can also use an earlier release from the pipe that last
read its slots. When a single wait protects several slots, the planner places
the record after the last reader contributing to that shared wait. It checks
the completion facts available at the record against subsequent requirements
on the original control flow, including event reuse. It keeps the candidate
only when it can realize the release with the existing flag budget and wait
placement.

For a recurring FIFO receive, the importer tracks the last local reader on each
pipe through aliases of the borrowed tile. When a wait at the next pop would
also capture unrelated work, the planner can transfer completion immediately
after the last reader. The pop and its reader execute in the same control arm,
so moving the service uses the same number of event commands per visit.
The planner rechecks storage dependencies across branches and loop iterations,
and the allocator checks consuming-event reuse. Acquiring the release at the
reader can also order other loads on the receive pipe earlier.

A shared wait can order independent operands. For example, the left matrix
move needs the earlier query load while the right move needs the later page
load. The planner can keep the original page publication, deliver the earlier
prefix to the first move on a free directional event, and postpone the page
wait until the second move. It checks physical byte overlap, native
reservations, intervening commands and the reverse handoff that orders
consumption before the event's next publication. In a longer run of consumers
the conservative dataflow can also nominate an earlier capture and restore
the remaining prerequisites when a later consumer first needs them.

For a verified work loop on one core, the compiler can simplify synchronization
conditions in a small child loop with constant bounds. It evaluates each
eligible condition at its original iteration coordinates and can split the loop
into two successive ranges or group two successive iterations. A candidate
must save control work and fit the same per-function growth limits used for
local scheduling. The compiler charges the extra payload sites and the whole
replacement control tree. Payloads,
local commands and authored FIFO operations keep their execution order.

At a single cut in a structured endpoint, several generated SET/WAIT pairs
can deliver completion to the same local pipe. For example, a third pipe
that has already waited for two producers can deliver both completions in
one pair. The planner compares the original batch with a smaller subset
of its pairs and with a single relay. It accepts a saving only if every
queue sees the same payload completions at subsequent issues and at fences
that observe completed commands. It also checks that earlier event
consumptions remain ordered before reuse. A new relay needs an available
directional ID. Inside a loop, retained commands must carry its consumption
back to the publishing pipe before the next visit. These checks use the
original control flow and introduce no guards. If the relay would also
deliver unrelated work, the original batch remains eligible.

For an inlined child sharing the parent event allocator, the planner removes
an entry service if removal preserves the incoming completion state. It can
also use a wait inside a straight-line child to cover an incoming access at
its first conflicting payload. The proof tracks the prefixes captured by each
record and delivered by each wait. A fixed-point replay checks the proposed
removals together against later consumers, skipped branches and loop backedges,
with all other services fixed. Physical allocation checks event reuse.

A retained child can inherit completion from a preceding region or from the
previous visit to an enclosing loop. The physical query carries both schedules'
live payload prefixes, published events and prior wait occurrences across
each region. It checks the first visit separately and composes the backedge
until no new relative order of live occurrences is reachable. A skipped visit
passes through the incoming state. Small local loops can be evaluated at their
concrete coordinates to resolve phase guards and keep directional event IDs
distinct. Removing generated entry commands requires equal payload prefixes
at every issue, consumption before every republication and no live flags at
exit. If a service is needed on a backedge but first-visit removal passes the
same checks, its commands execute only after the first iteration. When a repeated
region ends in a branch on an invocation-invariant scalar, the planner can also
replay the taken exit separately. The next entry skips each handoff that this
exit already satisfies. If the exit was skipped, the entry keeps the original
event IDs and command order. Conditions that depend on the visit remain subject
to the full backedge proof. Unsupported
native effects, control or proof limits retain the original handoff.

For A2/A3 FP32 row broadcast with a contiguous column carrier, the native
effect covers the staging groups that can fit within the original destination
row capacity. The selected small-row implementation broadcasts groups of eight
rows to eight 32-byte blocks, then reads those blocks in both normal and
count modes. The full 8 KiB workspace still governs explicit operand separation
and allocator reservations. The smaller access range can eliminate an edge
to a disjoint placed byte range. Two broadcasts still conflict through their
shared scratch, even with separate explicit operands.

A loop head can reuse storage first touched in the prologue. The first
overwrite may need a pre-loop reader to finish, while later overwrites need
the previous iteration’s reader to finish. The planner separates the first
visit from the backedge fixed point for the unconditional first payload of a
qualified innermost sequential counted loop. This includes loops nested in
branches or other loops. For example, a reduction can acquire the previous
row’s store completion at entry and carry it across iterations as long as
no iteration needs another completion from the store pipe. For nested loops
and functions with multiple loops, the planner hoists only entry-only
services from pipes that issue no payload in the loop. It keeps every other
service at its original cut so it can still establish event reuse. A single
top-level loop can additionally guard backedge-only services to execute after
the first iteration. If a backedge source pipe is provably empty at that
loop's entry, its wait can execute on every visit.
The first wait then captures an empty prefix and the recurring event pair can
acknowledge reuse without a separate return event. Both analyses use
physical storage overlaps, including aliases. A conditional access can
therefore renew a debt on a later visit. The generated loop keeps its original
bounds and payload body.

The same invocation drain and whole-kernel ownership rules apply. This policy
does not silently replace successful exact mathematics after an export failure.
Its identity is retained by context cloning, JIT caches and route reports.

## Finite Vec coverage

The AIV path reuses the same demand analysis, placement and flag allocator. It
admits full-valid static rank-two Vec loads/stores and elementwise operations
from the shared Buffer recipe catalogue. Constant scalar operands are ready;
arbitrary scalar-producing computations are not admitted. The shared Buffer
verifier enforces each instruction's in-place alias policy.

The same path admits the shared `row_max`, `row_sum`, `row_expand_sub` and
`row_expand_div` recipes, including full-valid contiguous column vectors.
Reductions read the source and write the destination plus an enclosure covering
the whole declared scratch buffer; broadcasts read both inputs. Minimum demands
and selectors are relative to these modeled effects, not a claim of exact native
scratch-byte recovery. The existing verifier rejects illegal scratch overlap,
and the resource catalogue reserves native V/S event IDs before allocation.
General column-major matrices and partial-valid descriptors remain unavailable.

The original `examples/intermediate/02_softmax.py` now selects PyPTO autosync and
generates C++ through PTOAS. Host checks cover its modeled accesses, covers,
queries, selectors, matching and physical reuse, plus repeated small pipelines
with scratch reuse and counter resets. Retained sizes remain constant as the
tested loop count grows from 4 to 1,000,000. The original RMSNorm and LayerNorm
examples still delegate: their complete bodies are not selected for Buffer IR.
This is an earlier lowering boundary, not an autosync allocation failure. These
new cases have no device qualification.

Placed Vec allocations and static subviews share a byte-address domain. Nested
subviews preserve the original row pitch; dense reshapes preserve their byte
extent. Overlapping allocations remain overlapping even with different SSA
names or element widths. Dense accesses require one interval; strided windows
require one interval per physical row. This cost depends on static window size,
not loop trip count. Partitioning sweeps write-rectangle row events, splitting
columns only at active writer boundaries, while retaining holes and read-only
domains. A shared row/column index finds classes intersecting the full affine
access envelope; the exact membership proof still checks each candidate.
For W writes and C output cells, partition construction is `O(W log W + C)`;
general overlapping rectangles can still produce quadratic C. `class_tests` counts membership checks;
`class_lookup_tests` separately counts binary-search comparisons. The shared
analysis still enforces its existing per-visit membership and refresh premises
before using a compact repeated result.

Qualified rotating placements use a shared footprint resolver. It records the
slot selector separately from the rectangle inside a slot. For example, an
outer visit can select `outer % 2` while an inner visit reads the columns
starting at `inner * 16`. Exact import retains both frames. Conservative
dataflow tracks the slot history and encloses the inner visits in a ranged
matrix box. For an ambiguous peer receive, the possible bytes cover the whole
ring and the receive supplies no definite whole-ring overwrite.

Mat extracts and Acc-to-Mat inserts use the same canonical rectangle. A
transposed Mat view maps its offsets and extents back to the allocation's
axes before dependence analysis. Exact admission still checks the original
native alignment for each transfer and keeps a rotating slot selector
independent of the insert's within-slot offset.

When qualified placed Mat descriptors overlap across different layouts or
extents, conservative dataflow splits the region at physical byte boundaries.
A full-tile load participates in every region it covers. An extract and an
insert can overlap in time when their possible byte sets are disjoint, even
when a full load spans both sets. For affine subtiles in a constant sequential loop of up to
eight visits, each physical region can also carry the visits on which an operand
touches it. The backedge advances pending reads and writes by one visit. The
loop exit retains their possible bytes for later consumers. Longer loops and
unknown coordinates use the region spanning all visits. A possible touch
never establishes a full overwrite.
Clusters with unsupported layouts or too many physical byte runs use the
coarser enclosure.

Dynamic valid-state updates, runtime view offsets, unproved selectors and
noncontiguous reshapes require their own importer and readiness proofs. For
qualified A2/A3 dense Vec transfers through the same unchanged rank-two GM
descriptor, conservative dataflow can distinguish disjoint row or column
windows using the tensor pitch, bounded origins, and proved loop strides.
These bounds describe possible accesses across all visits. Independence across GM
formals requires an all-caller allocation proof or the explicit disjointness
contract.
The exact route continues to use its per-occurrence GM rectangles under that
contract.

A same-MTE2 demand can have valid minimum-demand analysis but no qualified local
barrier mechanism. That is an executable-export refusal, not an empty demand.
Native fixed event owners are reported separately as `native_reserved_ids` in
the research physical result and excluded from the appropriate AIC/AIV pools.
The allocator and eligible pool sizes are unchanged.

Host regressions cover original add/multiply examples, overlapping allocations,
nested pitches, in-place operations, zero and repeated visits, byte access
agreement, actual covers, four-event queries, selectors and causal flag reuse.
PTOAS C++ generation is a separate check; no new device qualification is implied.

## Native accumulator protection and scalar barriers

For the named manual `a2a3` target contract, consecutive Mmad operations on the
same physical L0C accumulator may omit their storage synchronization when
`floor(M/16) * floor(N/16) >= 10`. The importer checks effective full-valid shapes,
compatible Left/Right/Acc operands and dimensions in `[1, 4095]`. This implements
the [Mmad synchronization optimization](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.html).
The rule is not a blanket matrix-pipe or FIX-pipe exemption.

Physical accesses and boundary selectors remain unchanged. A provider certificate
filters only protected storage witnesses before finite reduction and crossing
reduction; explicit prerequisites are never filtered. Sparse counters establish
that every intervening matrix operation qualifies on the same accumulator and no
other access touches it. Counts include original loop multiplicities and counter
resets without unfolding visits. A FIX read breaks protection. Reinitialization
never consumes incoming protection; identical placed aliases share the same
physical identity. The rule adds no completion-before-start event edge. The ordinary frontier scan
remains valid: native start order carries incoming obligations forward along a
protected writer chain, and native completion order carries its outgoing
obligations to later consumers. Read-only WAR hazards remain explicit.

First-matrix initialization followed by accumulation is supported. A conditional
initializer after another matrix site keeps conservative treatment: its
startup-only internal demands need a richer family activity contract. Unknown
targets receive no exemption, and physical lowering rejects a target different
from the retained analysis contract. Minimum-demand and order-equality statements
refer to this selected hardware/effect contract, not every possible native
optimization. A local barrier at the consumer can complete intervening work on
the same pipe. In that case the physical command enforces a stronger order
than the exact demand.

`PIPE_S` barriers are forbidden. Physical qualification and emission admit local
barriers only on M or V. The numerical service can consume explicitly supplied
scalar native-order edges; these do not remove cross-pipe readiness obligations.
Scalar payload import remains unavailable, so unsupported scalar programs retain
the existing delegation path instead of gaining a fabricated scalar barrier.
The [PipeBarrier specification](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0271.html)
states that scalar synchronization is automatic and a scalar barrier causes a
hardware error. Host regressions validate the graph consequences under these
contracts; they are not new device qualification.

## Indexed Buffer contracts

The opt-in importer consumes the shared `buffer.gather` and `buffer.scatter`
recipes for full-valid, placed, dense AIV buffers. Indices are valid flattened
physical element offsets into the supplied local buffer; this is the operation's
caller contract, not a statically proved bound or support for arbitrary pointers.
Gather reads use a whole-source enclosure and scratch writes use a whole-scratch
enclosure. Scatter clears its whole destination, so that write is exact under
the shared contract. Index reads and ordinary destination writes remain explicit.
The retained diagnostic labels each access `exact` or `enclosure`; covers and
boundary selectors refer to this selected model. Conservative covers need not
be the concrete execution's minimum covers, but their closure covers its conflicts.

The existing native-resource catalogue reserves manual-mode V/S helper flags;
allocation and hybrid PTOAS delegation are unchanged. Missing placement, partial
valid extents or illegal writable aliases still refuse transactionally. Row-major
padded row-reduction output from PR #3333 remains outside this full-valid Buffer
contract; integration of that API does not silently admit its padding as data.

## Ready invocation coordinates

The pass gathers bounded integer coordinates from the compiled program's direct
Call/Submit sites before analyzing kernels. It joins all sites, preserves original
formal positions, and leaves unknown bounds unproved. The importer can factor a
common translation out of every access to a GM domain after checking the original
arithmetic and allocation bounds. The translation may contain loop-invariant
quotients and remainders of caller parameters or the launch index. The planner
compares the remaining relative accesses under the existing GM alias policy.
Physical storage queries evaluate the translation at the supplied original
coordinate bindings.
See the [parameterized prefill contract and checkpoint](https://github.com/tonibohnlein/pypto/blob/365b803a45072f1c00e8eca5da9942bd9828685f/docs/en/dev/ir/16-parameterized-prefill-checkpoint.md).
Explicit bounded INDEX formals may name a dynamic leading GM extent; accesses
must fit its smallest admitted size and selectors require its actual value.
Original-width arithmetic and casts need nonnegative, value-preserving proofs.

Perfect constant loop nests with invariant effects retain their original frames
and use a checked mixed-radix occurrence ordinal for physical commands. This
specialization does not cover moving inner slices or accumulator-reset branches.
The qualified nested projection construction below extends this baseline when
caller, access and scoped endpoint evidence is available. Arbitrary symbolic
nesting remains unavailable; qualified nested token transport is described in
the [logical pipeline](60-logical_sync_pipeline.md).

## Parameterized nested projections

The configured Qwen output and combined gate/up projections use the same
opt-in pass. Closed-program caller and launch evidence qualify ready invariant
coordinates; numerical regional composition preserves resident operands,
accumulator initialization and counter resets. Every activation case must
qualify before the original payload body receives guarded command cuts.
When launch cases differ only in the trip count of an original symbolic-start
loop, lowering can use first, last, previous-visit or next-visit predicates
if they select the same physical commands in the same order in every case.
Six-ID allocation uses the existing sufficient certificate. Unsupported
coordinates, same-pipe mechanisms or resource evidence still delegate.

Physical lowering can split a qualified innermost loop into up to three
constant-bound phases at assigned endpoint boundaries. Loops with fewer than
four trips are eligible only when every phase is a single visit. Each phase
emits the original visits and the same allocated commands at their original
payload cuts. With the residual enclosing-loop guards accounted for, the upper bound
on the specialized loop's control work, including its loop headers, must be
below the lower bound for guarded lowering in every launch case. The compiler
charges each duplicated payload site and the full expanded replacement across
the leaf, and preserves guarded emission when the growth budget does not fit.
This selection does not expand invocation cases or period residues.

Between two adjacent payloads, the scheduler can evaluate a shared slot or loop condition once
for both synchronization decisions. It may copy one intervening local synchronization command
into the two mutually exclusive arms. Each path executes that command in its original position
and preserves every payload and event ID.

In a regular loop, the same predicate can also guard commands on either side
of a result-free Buffer operation. The scheduler can copy the operation into
both arms so each visit evaluates the predicate once and executes the operation
once. It can also copy an immediately following, unconditional SET or WAIT
with its allocated event ID. Across the function, folds that copy only the
payload get first use of the code-growth budget. Each copy is charged for its
expanded operands, including tensor dimensions and loop-carried initializers.

For an already selected command cut, the scheduler can also compare its
original guard forest with a shared decision for an endpoint interval or
event-ID residue. It specializes both arms using the same frozen emitter.
The query checks all points of a bounded product of original cut coordinates.
Every point must retain the exact ordered commands, including literal IDs,
and stay within its original decision count and total modeled control work.
The work model counts scalar operators, bindings and decisions. At least one
point must execute fewer decisions. The query checks scalar bindings in each
frozen scope, preserves the static command leaves, and charges additional
control nodes to the function's growth budget.
It inspects up to 48 command descriptors, 12 candidate decisions and 256
coordinate points per cut. Unsupported coordinates keep the original forest.

See the [pipeline checkpoint](https://github.com/tonibohnlein/pypto/blob/365b803a45072f1c00e8eca5da9942bd9828685f/docs/en/dev/ir/18-qwen-prefill-pipeline.md) for exact
premises, independent bounded checks and remaining selection limitations.
This does not qualify arbitrary symbolic nesting, the full prefill model,
native invocation completion or device behavior.
