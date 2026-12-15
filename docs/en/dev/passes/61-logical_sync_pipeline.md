# Logical synchronization stages (experimental)

The standalone `insert_sync`, `optimize_sync` and `lower_sync` passes separate
minimum-demand analysis from logical completion IR and physical event ownership.
They run after physical placement and Buffer lowering. They do not change the
default pipeline or enable experimental autosync automatically.

```python
from pypto import passes

# This is an explicit caller promise about distinct GM argument allocations.
with passes.PassContext([], autosync_disjoint_gm=True):
    logical = passes.insert_sync()(placed_program)
    logical = passes.optimize_sync()(logical)
    physical = passes.lower_sync()(logical)
```

## InsertSync

Insertion uses the existing placed-access importer, retained minimum-demand
analysis and original-coordinate logical exporter. It creates non-consuming
completion tokens, with records after producers and waits before consumers.
Its exporter supports qualified repeated bodies and single-region rotating
slot streams using scalar token histories. Finite numerical crossing exports
use occurrence captures as described below. Qualified constant nested frames
also support scoped logical insertion and qualified physical lowering as described below.
Unsupported inputs raise; standalone insertion does not delegate.
A new insertion request must not contain existing synchronization.

Exactness is relative to the admitted access model. Scratch enclosures, native
hardware rules and the explicit GM alias contract retain their existing scope.
Both synchronization policies try exact demand, including qualified read-only
projection. The `conservative_prefix` policy can also try regional prefixes.
Known calls establish which tensor formals are separated at every launch.
The standalone `autosync_disjoint_gm` promise can establish separation at the ABI.
For a known caller, passing the same allocation through multiple formals preserves
their possible conflicts under either GM policy.
If a regional refinement passes its logical checks, insertion can select it without
consulting the directional event palette. Allocation happens only in physical lowering.

A guarded A2/A3 accumulator writeback can compose with a counted matrix body.
The proof checks a positive full-column Acc row prefix, the output row extent
from the original invocation, and disjoint output column bands across the full
visit domain. Acc accesses that share those bytes must cover the full placed
window. When the store can be skipped for zero rows, the proof analyzes both
invocation cases. It keeps possible output-to-input hazards under the may-alias
contract and supplies order for all admitted GM base displacements. The
projected Acc window and output bands do not supply physical point selectors.

Small placed Vec regions can also prove exact demand with unresolved GM
addresses. The finite provider checks all truth valuations of admitted
invocation-invariant guards and proves the visit count over the established
launch domain. At each original cut the native implementation and valid-shape
analysis establish mandatory physical byte accesses. Local enclosures and
potential GM aliases supply the possible conflicts. When every possible
completion-to-issue edge is already reachable through mandatory conflicts and
native issue/completion order, the two conflict closures have the same covers.
This certificate concerns order and supplies no storage boundary selectors.
A current-prefix export additionally checks that each selected producer is
the latest issued payload on its pipe at the consumer cut. Physical binding
checks matching, barriers and ID reuse independently. Its acknowledgments may
strengthen the exact logical order.

A bounded terminal loop can have one straight-line payload sequence under a
guard. Skipped visits issue no payloads, so every execution is a prefix of
the sequence repeated for the maximum visit count across workers. The proof
indexes **active** visits and uses only footprint bounds valid at every
original cut. It preserves the guard and checks that one wait recipe at each
cut implements the required order at first entry and at every recurrence.
The audit marks the reported maximal trace with `active_visit_prefix`.

Bounded nested Vec regions can use the same prefix proof when an original
row-origin comparison selects a prefix of a block-strided outer loop.
Under that comparison, a positive-cap remainder establishes the inner
active-row guard at its original cut. The analysis retains both original loop
digits, checks conflicts between visits, and uses proven caller allocation
origins and disjoint physical row or column bands for GM independence. The
native footprint distinguishes one-repeat FP32 row reductions, which bypass
explicit scratch, from wider qualified reductions that access it.
The binder replays each admitted prefix, including the empty case, and uses
the original loop digits to place captured completions and waits.

A bounded work loop with nested idle arms can also select a subsequence of
its original visits. A payload branch may use an immutable invocation
parameter through an original scalar alias. Before compressing visits, the
proof checks the original GM row coordinates at every qualified worker and
work position and rules out overlapping bands between distinct visits.
Cross-formal separation still requires caller evidence. Each invariant mode
gets one maximal event tape. The literal commands follow the active ordinal
through skipped visits, and terminal waits consume any flags left by the
shorter tape after its last payload. The empty case publishes no flags.
A saved plan must still forward every live loop token unchanged on skipped
arms and use immutable mode selection.
If a same-pipe barrier would complete a newer independent payload, two
allocated directional flags can relay the captured fact through an async
queue. Full completion-to-issue replay must match the original token order,
including when the relay queue also issues payloads.

Finite Vec scalar scans admit fixed source bounds, blocking local reads and
writes at proven original byte coordinates, and scalar-only value selection
and recurrences. A value-only branch can carry an opaque scalar result
without choosing a payload path. A data-dependent payload choice inside a
scan requires its direction to follow from the original coordinate or scalar
facts. An invocation-level payload choice can retain separate exact command
tapes. A selector must be available at its actual command cut.
Local DMA byte windows require equality of the active descriptor extents and
the original transfer shape. A qualified dense insertion uses the selected
source row length and its placed destination coordinates. All unproved GM
aliases remain possible hazards, and native scalar issues inherit completion
of earlier scalar instructions.

At each issue, the finite proof checks the latest required or possible
completion on each source pipe. Audit `possible_conflicts` counts the
unresolved possible frontier representatives checked in this step. If the
symbolic GM search exhausts its work budget, the upper graph retains an
untested candidate and still requires equality with the lower closure.

When caller origin information separates the buffers, the finite proof may
also rule out cross-formal conflicts. Same-descriptor stores in disjoint
affine bands remain independent across visits. A saved plan revalidates the
caller ranges and allocation identities that justified these omissions at
every launch. Footprint proofs can depend on a caller's block range even when
the loop bounds are literals. A later issue on the same pipe can make a
current-prefix record too broad. The optional completion history captures the
selected producer at its original cut and carries its token through branches and
loop visits. The bounded binder interprets actual token uses in every admitted
activation and uses the existing finite allocator. It groups equal command
sequences at their original cuts. When reachable predicate masks have the
same worker and visit selector, the emitter shares that selector and reduces
the remaining invariant test. The original cut supplies the reachable domain
for each reduction. Every generated guard must have its operands in scope
where it executes in the exported logical IR or the final physical schedule.
The binder also replays the emitted commands and payloads against the allocated traces.
For a complete finite Vec invocation this allocation runs before closed-prefix
lowering. Distinct directional IDs can serve independent transfers. Reusing an
ID requires the previous consumption to reach the next publication. If the
finite proof or palette is insufficient, a supported closed-prefix transaction
can supply that ordering with a reverse acknowledgment.

For matrix roots the numerical composer uses the same original loop and
accumulator rules. A singleton visit can partition on a direct counter
threshold and retain each selected child with its following transfer. If
each case has one GM store and the last DMA load completes before that
store issues, native load completion order covers all potential GM
read-to-write conflicts. Compact order can then be exact under unresolved
external addresses. When an admitted invocation case selects one original
arm, command placement uses that fact at cuts inside the arm. In caller-qualified roots, each isolated output band
can instead be projected when one static store has disjoint rectangles
throughout its original visits, including atomic read and write effects at
the same occurrence. Projected GM storage has no point selectors.

A qualified regional last-reader transfer carries the latest completion token
across the child loop and supplies it at the parent overwrite. A skipped read
yields the incoming token. A completed initializer represents absence when
there is no preceding reader. The physical consumer rechecks this token
structure and derives matching activation guards before allocating a consuming
event.

At a retained child exit, the first following overwrite in a straight-line
parent can use a completion token yielded by the final visit of a proven
nonempty counted loop. The token records the last source
access that reads the overwritten bytes, so a later store to disjoint bytes can
remain in flight. The parent replays its hazards with this narrower prefix,
including any dependencies the earlier wait had provided through another pipe.
If the read may be skipped, the byte overlap is unresolved, or the narrower
prefix leaves another hazard uncovered, the parent keeps its conservative
services. Physical lowering rechecks the record and wait cuts. Sibling
transfers reuse a directional ID only when an intervening reverse acquire
orders consumption before the next publication.

When two fixed-count child regions touch the same storage, a write private to
one visit of the first child may still matter at the second child's entry.
For a qualified moving rectangle the numerical composer partitions the shared
storage at its row and column endpoints across the original visits and slots.
Every point in one cell has the same access membership. The composer uses the
children's first and last readers and writers on these cells to derive crossing
demands. Bounds on endpoint enumeration and cell count limit analysis work.
Exceeding either bound declines this proof. The emitted payload loops keep
their original trip counts.

GM accesses within one invocation may share a worker-dependent origin, such as
a tile column computed with the remainder of the block index. The importer
checks each original address against its allocation and compares the common
translation across accesses to the same storage. Their relative windows then
suffice to derive demand. A physical point query restores the translation for
the supplied worker and scalar arguments. Potential aliases between different GM
formals remain subject to the caller's alias contract.

## OptimizeSync

Optimization verifies token schemas, execution ownership and lexical SSA uses.
It simplifies join bindings with completed or identical operands, removes waits
on known completed tokens and redundant waits, then removes unused record,
completed and join bindings and token aliases. A live record remains tied to
its original capture position. Join simplification and liveness each traverse
shared expressions by distinct DAG nodes and edges.

`LowerSync` also accepts well-formed logical IR directly. Dependence coverage
and physical feasibility require separate proofs.

## LowerSync

Lowering supports straight-line finite token programs and the canonical
constant-lag loop form and qualified constant nested frames described below, over admitted placed Buffer payloads. Lowering uses a separate payload qualification entry point sharing
descriptor, coordinate, control, pipe and native-resource checks with insertion.
It does not reconstruct dependence footprints, physical interval exports or
storage startup summaries. Unused scalar formals need no range proof, and
unused tensor formals need no access-model geometry. Native
layout, placement, extraction and arithmetic qualifications remain required;
coordinates actually used by those checks still require current caller evidence.
Insertion and lowering collect caller parameter and block-bound evidence from their current
Program through the existing closed call/submit graph collector. For an ordinary inserted
candidate, lowering uses its recorded payload qualification mode and rechecks any required
caller proofs against the current Program. Parameter and block-index ranges may narrow.
A launch count folded into the payload must match exactly. When a plan requires
GM separation, lowering validates the required formals against the current call sites
and uses the standalone ABI promise for functions without known callers.
MsgPack and printed Python retain the caller requirements and the placed Buffer
body of a staged leaf. Reattach the leaf to its caller program before lowering
when those requirements depend on a launch.
Lowering interprets actual `sync.record`, `sync.completed`,
`sync.join` and `sync.wait` definitions and uses. A record captures the source
pipe prefix, including prior imported waits. Same-pipe joins denote conjunction;
for finite ordered records, the latest prefix subsumes earlier prefixes.

A non-consuming token may have several uses. Each physical cross-pipe handoff
has a distinct publication/consumption identity, even when publications share a
record cut. Physical IDs may be reused only with a causal consumption-before-
republication proof. The implementation shares the existing directional catalog,
native reservations and lane-coloring policy with the direct physical path.
For a structured plan, the allocator prefers a common ID for disjoint phases
of the same original SET or WAIT cut. It changes matched endpoints together,
within the existing directional bank set, and checks consumption before each
subsequent publication on the same bank. A conflicting preference can move a
single blocking lane if the exchange satisfies the same proof. If no legal
improvement is available, the original assignment remains valid. Once
allocation makes the phase arms identical, physical emission folds a pure, ready
conditional whose two arms contain the same literal commands at the same cut.
The same check applies when emitting a previously verified plan.

Unsupported control flow and unproved same-pipe placement report an unavailable
export. A capacity refusal is separate. Lowering does not reanalyze storage to
replace manually supplied dependencies. Hand-authored supported programs and
serialized programs use the same token interpretation.

In default per-kernel mode, `LowerSync` keeps the barriers from a supplied
barrier-only plan at their lowered positions. A caller can therefore order
independent operations with a same-pipe wait while PTOAS adds synchronization
for storage hazards elsewhere in the kernel.
This applies even when a caller built the token program with `InsertSync`.
The Default pipeline calls `RealizeSync` once. It sends the first exportable candidate
through the same optimizer and physical lowering. If binding refuses and the policy
allows recovery, it can try another candidate and record the failed stage and replacement.
When an automatic plan contains only local barriers, it hands the original placed kernel
to PTOAS for synchronization.

## Finite validity argument and costs

Within a straight-line invocation, each pipe's waits form an ordered chain.
For each modeled event, a fixed-size row stores the largest wait rank on every
pipe that can reach that event. Start and completion rows remain separate;
records join the completion row with prior imported waits. A wait joins the
recorded row with its destination's preceding start and wait state, then adds
its own destination rank. Induction over the statement list establishes these
rows without an all-pairs graph. Records on one pipe have monotone prefixes, so
a join of such records is exactly their latest prefix.

Each nonempty cross-pipe use receives its own SET/WAIT pair at the actual record
and wait cuts. Sharing a physical ID is admitted only when the previous wait's
rank appears in the later publication's row. For a fixed direction these legal
reuse positions form a suffix of the ordered publications. This supplies the
premises of the existing lifetime-chain coloring sweep. Its finite minimum
claim concerns this selected per-use command plan, not all possible realizations
of a non-consuming token. A supported same-pipe wait emits a local barrier at
the wait. If A writes a buffer, independent B follows on the same pipe, and C
needs A, that barrier completes both A and B before C starts. The logical
demand only requires A to complete before C.

New token interpretation costs are proportional to distinct expression nodes,
statement occurrences and token uses, with a fixed number of pipes. Indexed
lookups and coloring add logarithmic factors. Shared joins are memoized and
nested statement sequences are gathered once. Shared descriptor/control and
native-variant qualification costs are charged separately. Dependence access
recovery belongs to insertion, not token lowering.

## Canonical structured transport

The structured adapter accepts records immediately after an original payload
(or the whole qualified initialization/accumulation branch), and waits in the
contiguous block before their destination payload. It retains every actual use,
including repeated waits. It accepts completed-initialized loop carries that
unconditionally shift facts from that invocation's current record. For lag `d`,
the exact original `iv > start + (d - 1) * step` guard excludes the initially
empty history. Yield updates are simultaneous. A three-visit history yields
`[current, previous_1, previous_2]`, starting from three completed facts. The
resolver follows variable identities, not the ordering of carries, and rejects
cycles or histories rooted in another invocation. Only the first history output selects the final source visit; nonempty older
outputs are not accepted as final-source crossings. A crossing
into another loop must use an exact original-coordinate equality guard. Zero-trip outputs
remain completed. Starts, positive steps, types and normalized counts come from
the existing checked importer; no representative execution supplies a premise.

These checks justify translating each use to a direct completion-to-start
family. The order owner constructs periodic frontiers from those supplied
families without extracting covers. The original physical emitter consumes the
same families. A supported same-pipe barrier executes at the consumer cut.
For reuse, a proved `C_consumer(h) -> I_source(g)` yields
`WAIT(h) -> C_consumer(h) -> I_source(g) -> SET(g)` at the certified cuts.
This sufficient test can refuse feasible plans; structured lowering does not
claim a minimum physical ID count. Accumulator storage forwarding is not added
as a completion-to-start edge.

The periodic core takes `O(k(m+u) log(m+u))` work for `m` sites, `u` token-use
families and `k` pipes. It does not enumerate visits. Single-segment programs
need no boundary graph. Multiple segments share the existing explicit boundary graph (native per-pipe first/final ports
plus actual crossing endpoints): construction is quadratic in child port counts, and each
cross-region query takes `O(P+E)` graph work plus child queries. These costs are
separate from import, allocation and emission; compactness in trip count is not
a claim of linear total compilation cost.

### Numerical occurrence captures

A crossing may refer to an interior occurrence. Insertion retains one scalar
capture per distinct selected source occurrence. For source visit `v`, a
completed-initialized loop carry chooses the current source record under
`iv == start + v*step`, and otherwise preserves that same carry. Its final loop
result is exactly the selected completion fact. This differs from a shift
history: state is constant per capture, independent of the distance to loop exit.

Lowering verifies both pure token-yield arms, the same-carry recurrence, the
original invocation, record pipe and coordinate calculation. A capture may be
used only through its loop result; using its intermediate state remains
unavailable. A provably absent selected occurrence exports completed, not a
fabricated access-absence answer. Missing mathematical crossing export is still
unavailable. Multiple consumer uses share capture state but retain separate
physical publications and consumptions.

A point consumer uses `iv == start + w*step`. Each actual crossing endpoint is
registered as a port before the boundary graph constructs child-internal links.
Reference-forward paths across contiguous children decompose into these links
and supplied crossings/native boundaries; no path leaves and reenters a child.
Thus interior prefixes are preserved in token-order and physical-reuse queries.
The existing quadratic port-link construction is charged on the enlarged port
inventory. With B distinct captures, scalar state is `O(H+B)`; supplied exports
may themselves enumerate slots or rows. This is not a universal compact-interface
bound. The crossing adapter does not require or introduce new token operations.

Scalar history state is `H = sum(maximum active lag per source)`. Insertion
constructs `O(H)` carry/result/yield nodes and does not allocate history for a
family with no admitted uses. Indexed traversal costs
`O((N+F+H) log(N+F+H))`; interpretation is iterative and memoized. This retains
fixed-lag compactness as trip counts grow, not compactness in a binary-encoded
period. Mathematical demand/frontier storage keeps its existing representation.

After complete lowering with literal SET and WAIT sites, the pass publishes
the existing physical-ownership attribute used by Buffer codegen. This marks
ownership of the supplied logical protocol, not independent storage coverage
for handwritten tokens. Empty plans do not receive a fabricated marker. Existing
delegated slot restrictions and native multi-buffer size limits still apply.

Nested token frames without the scoped certificate below, arbitrary structured joins, non-completed carry entry,
cyclic histories, live older-result crossings, noncanonical guards and unavailable caller range evidence
remain explicit refusals. The opt-in production wrapper uses these same stages.

## Scoped nested insertion

For a retained original-region tree, insertion consumes its existing scoped
Cartesian demand families. Each endpoint retains its original frame identity and
mixed-radix coordinates. Axes must be a common enclosing prefix with exact
strides and bounds. The supported seam advances the last varying common axis by
one visit; longer lags and differing fixed common-frame coordinates without such
a seam remain unavailable.

A source fact exits each source-only inner frame through a completed-initialized
carry. A final-visit source uses an ordinary yield; an interior source uses a pure
token selection at the selected coordinate. Results are lifted outward one frame
at a time. For an adjacent enclosing seam, the outer loop carries that selected
fact into the next visit. Inner source and target counters may then reset to
different fixed coordinates. Initialization stays at the owning invocation entry.

The consumer guard is exactly its original Cartesian occurrence domain, excluding
empty entry facts. Records follow the entire qualified payload macro. Source
records may be shared as immutable completion facts; uses keep distinct identities.
The logical verifier checks SSA dominance in addition to the coordinate contract.

The construction adds `O(FD)` state and guard nodes for F supplied families and
frame depth D, plus indexed lookups and original-DAG name reservation. It does not
unfold row or trip counts. Upstream mathematical export construction is separate.
Constant original frame bounds or proved dynamic zero/singleton starts are required; other dynamic starts remain unavailable
without invalidating retained mathematics. These are logical insertion guarantees,
not by themselves a consuming-flag assignment. The scoped order certificate below
supplies a separate sufficient physical qualification.

The [scoped insertion receipt](https://github.com/tonibohnlein/pypto/blob/365b803a45072f1c00e8eca5da9942bd9828685f/docs/en/dev/ir/token-pipeline-m3b.json) records 29 focused
semantic/refusal cases, a 1,148-test broad gate, and a 150-test rebuilt token gate.
A nested collective derivative retains two record sites, three wait sites and
four carried facts as either row count or visit count grows to one million.
Numerical summary work still grows with logarithmic repetition composition.
Single-run production insertion measurements are descriptive, not speedup evidence.

```bash
/usr/bin/python3 -m tests.ut.ir.transforms.qualify_scoped_token_insertion \
  --output build-py314/token-m3b-qualification.json
```

### Interpreting scoped token uses

The diagnostic `testing.inspect_scoped_token_families` interprets the actual
scoped SSA program without a GM alias assumption. It verifies
logical SSA, strips only qualified pure token constructs, and uses current
payload qualification to identify original payloads and frames. No storage-demand reducer is
called. The returned direct-cut families have no assigned physical IDs.

A token pattern retains its source and original mixed-radix coordinates. Its
validity domain is exactly where it is non-completed. Completed initialization,
simultaneous carries and pure own-carry captures establish this invariant.
Consequently, intersecting an actual wait guard with that domain removes only
waits on completed facts. Guard conditions must describe exact rectangular
intervals in active original frames. Duplicated waits remain duplicated handoffs.
Source fanout that cannot be expressed by an injective common-prefix family is
unavailable, as are intermediate capture uses and displaced direct cuts.

The unary equation resolver is iterative and resolves each use in its exact
consumer domain. Capture-and-hold prevents caching solely by token identity.
For E inspected equation steps and frame depth D, pattern work is `O(ED)` plus
indexed/domain lookups. E can reach `UT` for U uses and T equations. Optional
family normalization counts indexed passes and candidate comparisons; candidates
within a group may be quadratic. Guard work is charged per supplied condition,
including revisits of shared guards and copying nested domain maps. No trip count
is unfolded. Import, verification and physical-reuse proofs have separate costs.

This interpretation can describe clipped intervals and longer histories than the
current insertion subset. It does **not** certify uniform repeated order or
physical reuse. Those require separate proofs before nested physical lowering
is admitted. The independent tests compare every expanded family use with
actual SSA execution, including changed captures, narrowed or removed guards,
completed entry, duplicate waits, serialization and resets. The
[interpretation receipt](https://github.com/tonibohnlein/pypto/blob/365b803a45072f1c00e8eca5da9942bd9828685f/docs/en/dev/ir/token-pipeline-m3c.json) pins the tested increment.

## Scoped numerical order and reuse

For an original region tree, `LowerSync` now interprets its actual scoped tokens
and constructs an order owner. It shares `BuildNumericalMergeOrder`,
`QueryNumericalOrder` and the existing direct physical allocator/emitter. It does
not call access conflict extraction, crossing generation or minimum-demand reduction.

The owner normalizes the supplied original schedule into static leaves,
contiguous joins and named repeats. It admits a token edge to its **proof graph**
only when that edge is active throughout all repetitions of its owning region.
A body-local edge requires full common ancestor domains. An adjacent seam requires
the original last-left/first-right body coordinates and the complete seam domain;
fixed suffix coordinates remain fixed after reset. First-only, last-only and other
clipped edges remain actual handoff obligations but are omitted from this proof graph.
Thus a positive query proves actual order; a negative query means unproved, not
absence from the complete token program.

Every join retains native start/start and completion/completion links plus its
supplied token crossings. Every crossing endpoint is exported before composing.
Binary repetition translates a seam between adjacent **original bodies**, even
when the children summarize many bodies. Caches belong to immutable body/seam
owners and include count and requested relative ports. Equal-sized distinct reset
bodies cannot share incompatible summaries. No accumulator footprint exemption
is converted into a completion-before-start edge.

A repeated handoff uses one reuse query for each mixed-radix successor carry
class: lower digits move last-to-first and one digit advances. All proof edges
are uniform at their named frame; a reference-forward path inside a contiguous
repeat cannot leave it and return. Translating that representative path therefore
proves every successor in the class. A clipped handoff can use such a uniform
witness even when its own edge was excluded from the proof graph. At direct cuts,
`C_consumer(h) -> I_source(g)` establishes `WAIT(h) -> SET(g)`. Failure reports
insufficient evidence and does not establish scarcity. For same-pipe barriers,
the scoped protocol proves that each producer precedes its consumer on every
selected visit. Native adjacency is an optional order-precision diagnostic.

The actual family inventory, including duplicates and exceptional uses, reaches
the unchanged allocator. No commands are removed to satisfy a proof or pool limit.
The owner survives through allocation and emission; its query callbacks borrow
that owner. Refusal preserves the immutable input. The opt-in `RealizeSync` wrapper now uses this actual-token route. Explicit
direct-realization APIs remain audit tools only.

Summary depth is logarithmic in repeat counts. B concrete external endpoints
propagate through `O(B log K)` paths; symbolic families do not expand into K ports.
The indexed merge kernel, port-set copying/comparison, source frame paths,
leaf-query construction and interface sizes remain separate costs. Counters report
distinct nonempty summary nodes and retained row entries, excluding cache aliases;
they are not a byte count for all owner/cache storage.

The bounded oracle expands the selected proof edges independently, checks all four
event queries and inclusion in the actual SSA order, and checks every accepted
reuse/barrier certificate. The physical oracle checks actual matching, causal flag
reuse, six-ID eligibility and equality to the selected token order. Serialization
and C++ generation are covered separately. The [receipt](https://github.com/tonibohnlein/pypto/blob/365b803a45072f1c00e8eca5da9942bd9828685f/docs/en/dev/ir/token-pipeline-m3d.json)
records scaling to 1,048,575 rows or visits: three SET sites, three WAIT sites and
24–26 arithmetic sites, with logarithmic summary growth. Single-run timings are
descriptive. Native/device and invocation-return qualification remain separate.

Unsupported DMA same-pipe mechanisms, nonuniform dynamic original-frame bounds, general
nonrectangular control and missing caller/block evidence remain explicit limits.
Resident replay/zero-inner cases retain their required logical ordering even when
the existing physical mechanism refuses.

```bash
/usr/bin/python3 -m tests.ut.ir.transforms.qualify_scoped_token_order \
  --output build-py314/token-m3d-qualification.json
```

## Migration and guarantees

`realize_sync()` is a transactional orchestrator of the same insertion,
verification and actual-token lowering services. The opt-in switch remains off
by default, and PTOAS remains enabled for delegated original kernels. A token
export or allocation refusal returns the original unsynchronized body; there is
no hidden direct-mathematics realization fallback. Preexisting logical tokens
and already-owned physical plans refuse before all delegation exits.

The wrapper collects caller evidence once because its own insertion preserves
callers, scalar definitions, payloads and control. Public `LowerSync` continues
to collect fresh evidence from its current input.

The historical direct construction is available through explicit testing APIs.
The invocation qualification driver uses those APIs for its baseline, so it does
not accidentally compare the new production path with itself.

The internal logical/physical proof alone does not establish invocation completion.
Public ownership now adds the existing A2/A3 `system.bar_all` immediately before
return, covering the final asynchronous payload under that primitive's contract.
Child lowering retains pending payloads. Fresh-entry and native macro assumptions
still apply; host order checks do not replace device qualification. Performance
comparisons must apply the same terminal-completion policy to both compilers.

## Caller evidence and dynamic singleton frames

Both passes consume explicit caller ranges, including the complete logical
block-index hull. A uniform scope is admitted when the whole hull supports the same imported
representation. Block-dependent hulls straddling activation boundaries use the
analytic partition described below; other varying domains remain unavailable.

For an invocation-invariant dynamic start, the existing importer can prove
uniform zero or one visits. Scoped token insertion and lowering preserve the
original start expression and ordinal zero. The numerical placeholder start
is never used as an executable coordinate. Zero-trip bodies need no descendant
frame export; any reachable missing frame still refuses. Arbitrary guards on
a dynamic frame remain unavailable, even if a literal guard happens to hold
for one sampled start. Flat loop transport continues to require constant bounds.

Fresh evidence proves coordinate validity, not fresh dependence coverage after
arbitrary program edits. For example, changing a caller to activate a body
that was absent during insertion can invalidate its supplied token protocol.
LowerSync still interprets that protocol; it does not insert missing demands.
Transformations changing payload/control/access semantics must preserve or
re-establish synchronization before lowering. The physical ownership marker
continues to certify only the supplied protocol, including manually edited uses.

Evidence collection is charged once per pass, so the complete pipeline runs it
twice. Existing expression-cache invalidations and call-graph work are included;
there is no global one-visit-per-expression cost claim. No loop visits or caller
values are enumerated. The unchanged PyPTO-lib matmul/GEMM, dynamic zero/singleton
frames, changed caller refusals, edited uses and original coordinates have bounded
independent token/flag checks. The activation transport described below extends this uniform-hull support.

## Invocation activation cases

The existing analytic activation partition is now shared independently of demand
analysis. It provides exhaustive, disjoint block-index intervals with checked
original-type arithmetic. Insertion qualifies each interval, then merges its
source-keyed token cuts and loop transports onto one original payload tree.
Records at the same original payload macro share a completion fact; each case's
carry/capture variables remain distinct. Every wait, including same-pipe waits,
has its exact invocation guard. Records and state updates are non-consuming.

Unused case state must still be defined over the full invocation domain. Records
remain after dominating original payload macros, carries start completed, and
zero-trip results stay completed. Captures compare original constant coordinates;
a proved dynamic singleton exports its original start expression. No record is
moved inside one initialization arm. These restrictions make inactive state total
without evaluating skipped payload work or manufacturing branch history.

Lowering strips tokens only to import the original payload/native contract and
re-establish activation domains. For each domain it interprets actual SSA uses.
A comparison of the original dominating block value is accepted only when proved
true or false over the complete interval. Nonuniform edited guards refuse; no
case label, token name or insertion sidecar supplies semantics. Inactive waits
produce no physical families, while actual duplicate uses remain distinct.

Each case uses the existing allocator with its own immutable coordinate owner.
Shared cut emission guards both commands and endpoint arithmetic. Exhaustive
exclusive invocation guards permit palettes to be shared between cases, under
the unchanged fresh-entry/closed-notification native contract. No allocation
algorithm or hardware exception changes. A failing case refuses the whole result.

For C cases, N original statements and T total overlaid token state, repeated
case traversal has an `O(C(N+T))` input cost; T can itself grow with C. Frame-depth,
guard-domain processing, numerical order summaries, payload qualification and allocation
retain their separate costs. This is not a constant-cost claim for arbitrary
activation partitions. The diagnostic token inventory reports parser Read visits, waits
inspected, invocation-case-disabled waits and emitted families. Read visits exclude
the nested wait-only traversal, whose wait leaves are counted separately; skipped
zero-trip bodies and empty loop-coordinate domains are not case-disabled waits. No visit count is unfolded.

Opt-in production orchestration uses the same activation transport. Public owned
lowering additionally supplies the invocation drain described in RealizeSync;
the activation transport itself proves neither native return behavior nor device
correctness.

## Perfect nests and original frames

Token insertion, payload reimport and mathematical inspection use the same
original-frame importer. Nested loops retain the structured source tree; finite
and constant single-loop inputs keep their existing leaf route. The obsolete
perfect-nest flattening option has been removed, so inspection exercises the
production representation. Invocation-case import follows the same contract.

Original loop objects, nonzero starts, nonunit steps, zero visits and counter resets
remain owned by that tree. Existing access, control and startup qualifications
still apply; this does not admit arbitrary nested rotating slots or symbolic trips.
The existing numerical merge supplies covers and boundaries before logical export,
and actual-token order supplies physical reuse afterward. Numerical interface
construction can cost more than the flattened periodic form. Count sweeps retain
seven families and at most five axes in the nested-DMA regression; a singleton
carry interval may omit an axis. This is a fixture bound, not a universal linear
bound for numerical interfaces.

## Closed current-prefix transactions

Actual-token lowering also accepts qualified structured sequences of closed
current-prefix services, including publications after imported waits and empty
source prefixes. For source `p` and destination `q`, one service is the ordered
logical sequence `record(p), wait(q), record(q), wait(p)`, with each wait naming
its corresponding record. The acknowledgment is already part of the supplied
logical order; allocation does not add it secretly. Contiguous same-pipe
record/wait pairs use the existing pipe completion mechanism, or the qualified
native scalar rule. For automatic conservative insertion the A2/A3 scalar
serialization contract excludes S→S when building requirements and outstanding
obligations. Scalar reads and writes still participate in every cross-pipe check.

The structural grammar requires common-control matching and no escaping tokens.
Sequences, branches and sequential loops compose closed transactions, including
zero visits, skipped arms and counter resets. Progress and role rearming follow
that grammar, not an unfolded trip count or storage-coverage argument. Existing
directional eligibility, native claims and reservations supply at most two roles
per used direction. Unsupported forms retain their existing alternative lowering
or explicit refusal; this is not general structured-token support.

The public insertion pass can consume an explicitly supplied retained child:

```python
with passes.PassContext([], autosync_disjoint_gm=True):
    children = passes.prepare_native_sync_children(original_function, [original_loop])
with passes.PassContext([], autosync_policy="conservative_prefix"):
    logical = passes.insert_sync(accepted_children=children)(original_program)
    optimized = passes.optimize_sync()(logical)
    physical = passes.lower_sync()(optimized)
```

`prepare_native_sync_children` performs one existing exact analysis of the whole
original placed Buffer function, then exports the explicitly requested loop scopes.
It uses the active context's target and GM alias policy, including possible overlap. It does not
analyze detached children or search for candidates automatically. Unsupported
whole roots or exports raise before any capability list is returned. An empty
scope list skips analysis and returns no evidence. Each immutable
`passes.NativeSyncChild` retains the shared original mathematical owner and has no
public constructor. The initial family has a native-only internal plan, local
effects and an empty event palette. The disjoint-GM premise used to analyze the
whole root is not inherited by its conservative parent: child exports still
refuse external-storage effects and caller/launch-specialized premises.
Original owner, scope, target, guards and coordinates remain bound to the
capability; clones, unsupplied caller premises and overlapping requested scopes
refuse transactionally. Parent entry services retain may-access effects at exit;
closed notifications do not imply completed payloads. Zero-trip child visits can
still pay entry-service overhead. Transport composition and automatic JIT child
discovery remain unavailable. Exact storage selectors
are neither required nor fabricated by this import.

### Compact predecessor selection after binding

An exact structured chain can carry its most recent native pipe through a
loop and select the next SET/WAIT direction from that history. For a terminal
loop with a proved contiguous active prefix, lowering clamps the original
loop bound to that prefix and places each already allocated pair at the end of
its matching predecessor arm. That pair executes only if another active visit
follows. When a scalar read and a store end different arms, each arm keeps
its own pair. The transformation crosses only checked scalar index work and
preserves the ordered native payloads and physical commands, including IDs.

For a bounded sequential loop with enough possible active visits, lowering
can peel the final visit. One entry test skips an empty prefix. The steady
loop executes each nonfinal visit and its existing transfer together. It
carries the last steady coordinate and computes the final coordinate once
after the loop, including when only the final visit is active. The final
body omits the outgoing transfer and preserves the original payload
branches. This duplicates at most eight static payload sites and 256
statement and expression occurrences. Short or oversized candidates keep
the per-visit continuation guard.

For a small unconditional chain with a distinct entering pipe, lowering can
emit one initial body and a steady loop with a fixed pair. The initial body
duplicates at most two static payload sites. Both peeling transformations require
permission to clone when the steady loop and the peeled body duplicate payloads.
They charge each additional native payload site and every expanded statement and
expression occurrence in the replacement against the leaf’s remaining growth budgets.
A one-visit unconditional loop needs only one copy. Noncontiguous activity, unproved
arithmetic, or unsupported command cuts keep the original bound encoding.

### Explicit eventful regional children

A separate original-context regional request supports whole local counted
children inside a conservative parent whose own control need not have a numerical
trip count:

```python
with passes.PassContext([]):
    children = passes.prepare_eventful_sync_children(original_function, [original_loop])
with passes.PassContext([], autosync_policy="conservative_prefix"):
    logical = passes.insert_sync(eventful_children=children)(original_program)
    optimized = passes.optimize_sync()(logical)
with passes.PassContext([]):
    physical = passes.lower_sync()(optimized)
```

The immutable capability retains the original owner, requested scope, ancestor
statements and a binding owner for one regional mathematical request. Dominating
signal-free descriptors preserve physical root aliases. The initial family
refuses external-storage effects, native event claims, free enclosing coordinates
and unsupplied caller values, including values referenced by shapes or valid
extents. Such values are never replaced by a representative zero. Original loop
and payload coordinates remain in the retained recipe; surrounding branch guards
and resets remain under their original wrapper. Failed batches publish no partial
capability list, commands or resource claims.

The parent tracks pending payload effects and directional event claims separately.
Each retained child reports the event directions its protocol may use, including
reverse acknowledgments introduced to close a loop and reservations made by
native operations. Siblings with disjoint buffers can still share a directional
event ID. When an earlier child can reach the current entry and both use
`p -> q`, the parent establishes a handoff from `q` to `p`. This orders the
earlier WAIT on `q` before the later SET on `p`. Mutually exclusive arms can
use the same direction without an inter-arm handoff.

`LowerSync` checks the supplied token program, including serialized programs.
It reserves the parent's directional IDs first and lowers each child with the
remaining IDs. At each child's original entry it checks that the handoff covers
the directions actually published by the child and its native reservations.
A record used as evidence captures only the pipe prefix at that record.
For a retained AIV child with a flat loop token family, an MTE2 barrier can realize a
same-pipe wait when the recorded MTE2 issue immediately precedes the consumer's
MTE2 issue throughout the token family's original loop coordinates.
Missing ordering evidence or event capacity causes qualification to fail.

The `testing.lower_sync_schedule` receipt includes each retained child's choices
and parent-gap records under labels qualified by its source-order region. Candidate
costs are local to each region, and the reported model savings sum the regional
estimates. The parent reports cumulative growth debits and counts emitted sites
in the final composed body.

A request batch builds one original-owner statement/definition index using
`ParentStmtAnalysis`; each region then visits only its own scope, ancestors and
necessary dominating bindings. `child.describe()` reports the shared index nodes
(counted once per batch), per-query scope nodes and captured definition count,
without running recognition or constructing exports. Independent batches build
their own indexes. No trip count is unfolded.
This does not establish general symbolic-frame, eventful transport or whole-Qwen
coverage.

## Explicit whole-module ownership

`LowerSync(require_whole_module=True)` and `RealizeSync(require_whole_module=True)`
request atomic ownership of every local AIC/AIV Buffer body in the supplied
Program. The default remains per-leaf flag-bearing ownership and delegation.
The explicit request refuses unsupported helper/external/SIMT domains and any
leaf that cannot be qualified; it never inserts fake flags as an ownership
marker. Operation and native-resource qualification runs even when the logical
program has no synchronization operations. Native-only/barrier-only plans retain
an invocation drain where payload or command completion remains outstanding;
a genuinely empty return has no asynchronous debt and needs no drain.

LowerSync preserves the supplied token program. Its ownership does not assert
that a manually supplied program covers every memory hazard; InsertSync provides
that separate guarantee. RealizeSync uses the same logical producer/consumer and
must additionally establish coverage for its selected exact/conservative model.

An accepted explicit request publishes the reserved `autosync_whole_module`
function attribute. Backend emission inventories the actual codegen subprogram,
including peer functions and generated helpers. Only a completely qualified unit
on the qualified A2/A3 target with preserved physical placement may pass
`--enable-insert-sync=false` to PTOAS. A requested unit with an unknown
peer/helper refuses rather than silently changing the supplied plan. Existing
flag-only deployment keeps downstream insertion enabled and relies on PTOAS's
literal-flag recognition.

The generated PTO carries a first-line ownership marker and a sibling
`<unit>.sync.json` manifest containing its SHA256, complete domain inventory and
bounded compiler options. Raw exports put the manifest beside the actual PTO
file, including grouped units. Debug rebuild validates this claim and restores
the qualified options; an edited owned PTO, missing manifest or unsupported
rebuild options requires recompilation from IR. The format detects accidental
artifact mismatch; it is not an authentication mechanism. The standalone PTOAS
CLI does not consume PyPTO manifests, so compiling raw owned PTO with that CLI's
default options is outside this ownership contract.

`test_whole_module_sync_ownership.py` exercises empty, barrier-only and final-store
plans, mixed helper refusal, per-unit compiler options, grouped raw artifacts,
serialization and refusal of edited/missing-manifest debug rebuilds. These are
host-model checks; no native cache-visibility or device-execution claim follows.
