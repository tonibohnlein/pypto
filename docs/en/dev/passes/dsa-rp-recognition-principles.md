# DSA-RP reuse recognition principles

**Whole-root and paired-window recognition are active.** For a fixed lowered function, **would sharing storage
introduce a wait between operations that could otherwise overlap?** This is
a counterfactual synchronization query. The [allocator](47-allocate_memory_addr.md)
chooses addresses. PTOAS remains responsible for synchronization.

## Questions for a proposed reuse

1. **Is sharing legal?** Consider distinct allocation roots in the same space.
   Respect lifetimes, mandatory aliases, declared storage and target restrictions.
   Keep pipeline-only separations subject to the existing retry policy.
2. **Can both accesses occur?** Find one feasible path and pair of visits,
   including a possible loop backedge. Which operation could still be reading
   or writing the old allocation when the new one starts writing?
3. **Which placements make their bytes intersect?** Use the actual views and
   the same visit bindings on both sides. A shared allocation range need
   not imply shared bytes for these accesses.
4. **What already forces a wait?** With the two allocations disjoint, would
   an existing data dependency, fence or target ordering rule already force
   the old access to complete before the new write can issue?
5. **What changes if the bytes overlap?** If the old access could still
   be in flight when the new write issues, sharing adds a completion
   requirement. Record the two sites, direction, execution conditions
   and paired byte ranges that establish it.
6. **How should placement use that evidence?** Price an ordinary pair once
   when a supported overlap condition holds. Keep the timing consequences
   separate. A new dependency can reduce overlap without increasing runtime.

For each candidate, distinguish **new order**, **no new order** and
**unknown**. One supported execution suffices to show new order. Ruling
it out requires covering every relevant execution. Unknown supplies no
proof of a soft hazard. It adds no penalty and changes no hard constraint.

Express a positive answer as **conditions on relative placement**.
For example, an old read of A at `[64, 96)` and a new write of B at
`[0, 32)` conflict when B starts 64 bytes above A. Equal bases leave those
accesses disjoint. The recognizer preserves the two ranges
for the solver without choosing either address.

## One baseline, many hypothetical placements

Build the baseline from the IR immediately before address assignment. Keep
the schedule, existing aliases, external memory effects and explicit
synchronization fixed. Give distinct optional roots independent storage
for this analysis, even if they could not all fit that way. This is a
dependency model, so it needs no feasible baseline layout.

For an old access `u` and an incoming write `v`, model the requirement as
`complete(u) before issue(v)`. Completion here means the old access
has finished using the shared bytes. Use this model where the target
requires that handoff. Test it against the baseline. Never feed
a hypothetical wait back into the baseline for another pair. A chain of
hypothetical waits may make some edges redundant in a final placement, so
the sum of pair weights is only a placement heuristic.

| Old access | Incoming access | Interpretation |
| --- | --- | --- |
| Read | Initializing write | Potential write after read (WAR). The refill could clobber data still being read. |
| Write | Initializing write | Potential write after write (WAW). The old write could finish too late. |
| Read | Read | No memory conflict. |
| Write | Read | A true read after write (RAW) can enforce baseline order. A first read of a new root needs a provenance check before treating it as reuse. |

For a partial write, consider only the bytes it initializes. For a read-modify-write,
check the old value it consumes. Never turn an unresolved correctness
requirement into a soft penalty.

## Track outstanding work with forward dataflow

Keep the [two local queries](dsa-rp-access-design.md) small. The operation
query identifies who reads or writes on which resource. The footprint
query maps one access to bytes for a particular visit. Only the recognizer
compares two accesses. It uses forward dataflow to ask whether the first
could still be using those bytes when the second issues.

| Fact | What to keep |
| --- | --- |
| Outstanding reads and writes | References to all accesses that may still matter, indexed by root and execution resource. Keep independent readers and disjoint byte ranges. |
| Completion | For each receiving resource, which earlier accesses must have released storage before its next issue. Preserve the scope of each proof. |
| Initialization | Which bytes of the incoming generation can still receive their first access, and whether that access overwrites or consumes old data. |
| Execution context | Feasible branch choices, loop visit or backedge, and index or slot bindings needed by the two sites. |
| Placement policy | Hard exclusion, pipeline group ownership and relaxation eligibility, kept outside the execution facts. |

A logical lifetime ending makes a root a reuse candidate. An asynchronous
read or write may remain outstanding beyond that point.

### Straight-line rule for exact accesses

Start with two distinct, legally reusable roots in one straight-line
region. Require an exact old access and a proven first write to the
incoming bytes. A read of `[0, 32)` in a 64-byte A gives a window against
a 32-byte B. Placing B at A + 32 leaves those ranges disjoint. A tied
read and write cannot initialize the bytes it consumes. Keep first-use
and completion evidence separate.

Track three facts separately for each lowered access. Issue starts the
access. Result readiness lets a particular consumer use a value. Release
ends the use of the storage by that access. Follow SSA lineage to find
the producer, then check what the consumer actually waits for. A result
can be ready while another operand is still in use. A transfer can read
a payload while the time of its release remains unknown.

For an access `u`, use `I(u)` for its issue and `F(u)` for release.
Share issue events only where the lowering guarantees a common issue.
Share release events only with evidence of common completion. Use the
following relations as a specification for a small reference test.
The optimized pass can compute the same
facts in a forward scan when every inter-operation edge goes forward
in traversal order.

| Baseline guarantee | Relation | What it proves |
| --- | --- | --- |
| An access starts before release | `I(u) → F(u)` | The access can still be pending at issue. |
| Ordered issue | `I(u) → I(v)` | Facts already true at the issue of u carry forward. The access u can still be pending. |
| Ordered completion | `F(u) → F(v)` | Waiting for v to finish also covers u. This alone allows v to start while u runs. |
| Required handoff | `F(u) → I(v)` | The receiver waits for u. This can follow from a proven payload dependence, a scoped wait or a target rule. |

Use the lowered schedule for issue order where guaranteed. A shared
pipe name, a descriptor use or an SSA edge alone supplies no completion
guarantee. Include mandatory alias and GM dependencies even when the
corresponding storage is outside the current placement problem. A fence
covers only the preceding work and receivers named by its semantics.

For each access `v`, let `before[v]` contain the IDs of accesses guaranteed
released before it starts. Let `finished[v]` contain those guaranteed
released by its completion, including itself. A value dependency adds
a handoff edge only when the lowering guarantees release before issue.

Merge only events proven identical, retaining all access IDs and incident
edges. At a shared issue, every access inherits all incoming waits.
At a shared release, `releases_at(e)` contains every ID released there.
It is empty at issue. If the merged order prevents a forward scan, leave
the affected comparison unknown.

```text
for e in topological order:
    released[e] = releases_at(e) ∪ union(released[p] for p in predecessors(e))
for each access v:
    before[v] = released[I(v)]
    finished[v] = released[F(v)]
```

For example, if a store's local read and GM write share a release, a wait
for the GM write also covers the local read.

Check incoming writes against earlier accesses using `before[v]`.
This check can run later in the allocation sweep. Never erase a reader
globally because one receiver waited.
Never include a proposed reuse dependency in the event graph.

For each old read or write at `u` strictly earlier in the IR than the
refill `v`, apply these checks.

1. Exclude accesses already covered by `before[v]` or proven unable
   to overlap. A wait for a later operation covers an earlier operation
   only if the baseline proves the necessary chain.
2. To report **new order**, require a supported pair of concurrent
   resources, a target requirement to order these conflicting accesses
   if they share bytes, and complete baseline ordering information for
   this comparison. With those guarantees, a missing path from `F(u)`
   to `I(v)` admits an execution with the old access still pending.
3. Otherwise return **unknown** for unresolved evidence. For example,
   an opaque operation that might wait for u before v blocks a positive
   inference. A proven full fence after it can still rule out the hazard.
   Treat an unmodelled task launch or multi-issue lowering as opaque
   wherever its effects could matter.

One positive witness establishes an ordinary penalty condition.
Without one, distinguish an unresolved comparison from a proof that
all relevant accesses are covered. Same-issue operands cannot witness a
handoff. The initial scope stays with cross-pipe penalties.

### When is the baseline complete enough?

Start with contiguous regions in which all relevant accesses, target
ordering rules and dependencies have known interpretations. Record waits
even at sites with no placed operand. Split the region at unsupported
control flow, opaque effects or possible reverse ordering. Give the
following sites a fresh region ID even when traversal resumes on the
same parent path. A positive inference requires the same supported
region and resolved endpoint facts. Crossing a split gives unknown
unless a separate proof settles the comparison. A split implies no wait.

Adapt production's `test_straight_line_completion_needs_nonempty_gm_raw`
in `tests/ut/ir/transforms/test_dsa_execution.py` to a direct handoff.
Store A to GM and reload into C. Assume a common completion point for
the store's read and write. Vary only the GM windows, keeping A and C
eligible for reuse. The table concerns this one read of A.

| Reload from GM | Consequence for the old read of A |
| --- | --- |
| Same nonempty window, proven payload handoff | The store must finish before the reload. Sharing adds no order. |
| Proven disjoint window, no other ordering | Using the store's result as a descriptor leaves a WAR witness if the pipes can overlap and sharing requires a wait. |
| Unresolved alias or unsupported partial overlap | Leave the comparison unknown. An independent proof of completion can still rule it out. |

For sequential ordinary stores to the same GM tensor, the returned
tensor must contain the later store's bytes in the overlap. This orders
the observable writes to each shared byte. If the first store required
a cast to finish before it started, the cast has also finished by the
second store's completion. The first store can still be active when the
second starts. A third store touching a different part of the second
window cannot inherit this proof through the second write alone.

An inferred wait covers the consuming issue. Its completion can carry
that guarantee through a proven payload handoff or a signal that
includes the issue. An independent later issue on the same pipe has
unknown order for the affected access unless another guarantee settles
the comparison. An explicit receiver wait covers subsequent issues on
that receiver.

### Control-flow rules

- **At a branch join**, union possible outstanding accesses and intersect
  guaranteed completion facts across reachable predecessors. Preserve the
  branch conditions needed to test a candidate. An old read under `p` and
  a write under `!p` on the same visit cannot witness a conflict.
- **At a loop**, include the entry path and feasible backedges. A zero-trip
  loop contributes no body events. A single visit has no backedge of its
  own. Start with proven adjacent visits. For general loops, iterate finite
  summaries to a fixed point and lose precision explicitly when needed.
  Keep a carried storage generation distinct from a fresh one.

### Worked example with two readers

Assume independent GM regions, distinct pipes that can overlap, and
whole-buffer Vec accesses. The listing shows lowered IR order.

```text
MTE2    A = load(x)
V       B = cast(A)
MTE3    store(A, out)
MTE2    C = load(y, row)
```

Both consumers need A's payload. Neither reader has to wait for the other.
Immediately before the refill of C, ask which reads of A could still be
outstanding **with respect to MTE2**.

| Baseline before the refill | Reads that can still conflict if A and C overlap |
| --- | --- |
| Independent load index | Vector cast and outgoing DMA store |
| Index needs a scalar from B and proves completion of the cast | Outgoing DMA store only |
| Full completion barrier after both readers | Neither |
| Same barrier only under `p`, unconditional refill | Both on the bypass `!p` |
| Barrier and refill both under `p`, barrier first | Neither on a path reaching the refill |

Keeping just the last reader would miss the vector read. Clearing all
readers when the cast finishes would miss the store. Two witnesses of the
same whole-buffer hazard still yield one ordinary unit-weight penalty.

Project the sets onto four accesses in listing order. Access 1 writes A,
2 reads A for the cast, 3 reads A for the store and 4 writes C.
For an independent index, assume only the following edges between
these accesses. MTE2 has `I(1) → I(4)`
and `F(1) → F(4)`. The payload requires `F(1) → I(2)` and `F(1) → I(3)`.
Thus `before[2] = before[3] = {1}` and `before[4] = {}`. Ordered completion
places 1 in `finished[4]`. If the target also guarantees total issue order,
`before[4] = {1}`. Both readers can still be active in either model.

If the index requires completion of 2, the projected set becomes
`before[4] = {1, 2}`. Reader 3 is still exposed. A wait covering both
readers gives `before[4] = {1, 2, 3}`.

**Write-only control.** Replace the first three issues with one vector
operation that fills A and has no subsequent reader. An independent
MTE2 refill of C can still require a WAW handoff if A and C overlap.
A vector-to-MTE2 completion wait removes that witness. A wait delivered
only to MTE3 leaves it in place, assuming no onward dependency to MTE2.

## Use the pipeline information PyPTO already has

- [LowerPipelineLoops](33-lower_pipeline_loops.md) replicates stages and
  records `pipeline_membership`. Reuse group and stage ownership from
  `BuildDsaAllocationPlan` to identify intended separation. Nested groups
  and tails can have different owners. `PipelineOrigin` is diagnostic.
- [CanonicalizeIOOrder](34-canonicalize_io_order.md) uses
  `BuildStmtDependencyGraph` to schedule a region. Use the resulting IR
  and its def-use information. A compound statement summarizes both arms,
  so a graph edge alone cannot prove completion on a particular path.
- [LowerPipelineToSlots](32-lower_pipeline_to_slots.md) has a useful
  preload, steady-state and drain model. Its explicit software pipeline
  currently requires the PyPTO planner and Tile IR. PTOAS slot rotation
  is another path. DSA-RP leaves these loops for replication. Apply the
  same visit questions to the actual lowered IR, including untagged loops.

A stage tag expresses intent. For example, a prefetched stage-1 load
moved before the last stage-0 read can already conflict by lifetime. If
it stays after the read, the two lifetimes may be disjoint while the
read is still outstanding. A completion fence can remove that exposure
without changing the stage tags.

Keep [existing solver policy](dsa-rp-design.md). An eligible pipeline pair
starts hard. On relaxation it receives the configured penalty (default 10).
Record independent hazard evidence separately for diagnostics. Count a
pair only if its translated windows overlap. The relaxation weight still
uses whole-buffer overlap, with no ordinary unit charge for that pair.

## Execution analysis implementation plan

**Status through X6.** The active DSA-RP recognizer builds one private
analysis per supported Ascend A2/A3 Tile function at `AllocateMemoryAddr`.
It uses indexed lifetimes and per-space pricing with whole-root and
paired partial windows. The plan below starts from `c991ad1d`.
A sequence, a branch inside a loop and a loop inside a branch all use
the same operation transfer. They differ in which program
points can follow each other. The straight-line rule above specifies one
trace through this analysis.

### What to take from MLIR

Use LLVM's [LastModifiedAnalysis](https://github.com/llvm/llvm-project/blob/72c2ab43551790ab482d86bdb1440aed0a6ce886/mlir/test/lib/Analysis/DataFlow/TestDenseForwardDataFlowAnalysis.cpp#L91-L216)
and [lattice helpers](https://github.com/llvm/llvm-project/blob/72c2ab43551790ab482d86bdb1440aed0a6ce886/mlir/test/lib/Analysis/DataFlow/TestDenseDataFlowAnalysis.h#L23-L148)
as a worked example. Implement the following small subset over PyPTO IR.

| MLIR example | DSA-RP adaptation |
| --- | --- |
| Resolve underlying values before transfer | Resolve all slots of one issue with `OperationEffects` and `FootprintAnalysis::Describe`. Use the same visit bindings for this issue. |
| Track the last writers and skip reads | Keep every relevant outstanding reader and writer. A later write alone cannot retire a pending access. |
| Merge reaching facts and propagate changes | Merge reachable predecessors, preserving which receiver waited. Revisit successors only on change. |
| Separate region and call transfers | Put guards, loop bindings, yields and exits on control edges. Keep `Submit` and its dependencies visible. |
| Share state across memory-free operations | Require an identity transfer for ordering, bindings and accesses. A zero-slot barrier can change completion. |

Keep the analysis local to this pass. The small event graph above is the
test specification. Building a new IR, linking MLIR or inserting synchronization
would add machinery that the placement query does not need.

### Execution analysis revisions

**R1** Keep the change-driven worklist and the explicit region edges.
The [dense forward example](https://github.com/llvm/llvm-project/blob/72c2ab43551790ab482d86bdb1440aed0a6ce886/mlir/test/lib/Analysis/DataFlow/TestDenseForwardDataFlowAnalysis.cpp#L91-L160)
revisits points when another analysis resolves a value. Here all footprint
inputs for one visit are available synchronously. An unresolved footprint
therefore stays unknown on that visit. The worklist can finish with unknown
facts. Completion alone never proves that two operations cannot conflict.

**R2** `Reaching::Join` uses set inclusion within each path class. A visit
can be an entry, the first backedge or a repeated backedge. The empty set represents
unreachable code. At the seventeenth distinct state a class becomes unknown,
which supersedes all of its earlier contributions. A duplicate causes no
change. The worklist forwards each change once per edge. Stable indices
let the analysis discard superseded facts without invalidating loop links.
`CheckJoinSaturation` exercises reversed and delayed predecessor arrivals.

**R3** Enter starts a local visit class and retains the source class.
On a nested exit, swap the source and local classes. This restores
the immediate parent for one nesting level. Deeper ancestry can merge.
The nine combinations bound precision independently of loop depth. When exit feasibility is lost, a proven fallthrough can still use
each actual preheader fact, including later arrivals. These continuations
forget prior accesses and loop results. They can prove only new hazards.

**R4** After convergence, record the pending spans and fresh bytes
together for each visit. Endpoint masks only select candidates. Comparison
uses the visit records, with separate meanings for unknown and empty
coverage. It never consults a live worklist or repeats a guard analysis.

**R5** The worklist owns all temporary state. It charges comparisons
on every join, including recovered and accelerated exits. Enumerate
independent Boolean inputs when their combinations fit one path class.
A scalar expression traversal inspects up to 32 nodes. Larger expressions
can lose precision. Neither limit bounds the trip count.

**R6** Check the exact queried site and byte against concrete traces.
For periodic runtime exits, project the remaining stop values by residue
once the last guard boundary is reached. For example, a stride of two
from zero can never land on the largest signed 64-bit integer. Forming
the next induction value there would lose otherwise provable exclusions.
Test both signs, bounds between strides and a wait at a finite cut.
Report corpus lowering and emitted penalties separately.

In the R6 host-side sample, all 28 PyPTO-Lib entries at `a2998c6`
reached `AllocateMemoryAddr` with Ascend910, DSA-RP and Tile IR. The
ordinary recognizer emitted zero edges across 103 AIC/AIV functions.
This check excludes pipeline-only penalties.

A separate probe selected accesses with known pipes, resolved bases
and nonempty byte ranges without visit bindings. It paired distinct
bases in the same space across different pipes, with a write second,
before filtering by allocation lifetime. Only six functions yielded
pairs. Taking the first 512 pairs at most per function gave 556 unknown,
12 excluded and zero exposed results. One function contributed 512 of
the 568 queries. This sample measures the limits of the probe. It cannot
establish that no hazards exist or measure the proportion recognized.

### Dataflow revisions D1–D5

The forward analysis keeps pending bytes, fresh writes and baseline
ordering evidence from the same visit. One feasible visit can establish
exposure. Exclusion requires complete coverage or an independent proof.
The allocator uses these results with its existing placement and pricing
rules. Each point admits at most `9 × (16 + 1) = 153` insertions, including
saturation. This bounds changes to the worklist, separately from the cost
of comparing endpoints.

#### D1 — Baseline and reference checks

The reference in `test_dsa_reuse_dataflow_reference.py` distinguishes
issue, observable write and completion. The native tests check both the
order query and the ordinary unit charge on the allocator input.

```text
V      y = cast(x)
MTE3   first  = store(y,     scratch[0:8])
MTE3   second = store(other, scratch[4:20])
MTE2   z = load(scratch[row:row+8])
```

Rows are half-open and 32 elements wide. The function returns the updated
scratch and consumes y and z. The prefix tests start with no prior work.
The guard controls only a full barrier. The suffix loads `prior`, casts
it to FP16 and loads `incoming`. The query compares the cast's read of
`prior` with the write to `incoming`.

| Query | Before | After |
| --- | --- | --- |
| x/z, reload at row 0 | Excluded, no charge | Excluded, no charge |
| x/z, reload at row 8 | Exposed, one unit | Excluded, no charge |
| Prefix `n > 0` or four Boolean inputs | Exposed, one unit | Exposed, one unit |
| Prefix `n % 2 == 0` or five Boolean inputs | Unknown, no charge | Exposed, one unit |
| Full fence between the prefix test's accesses | Excluded, no charge | Excluded, no charge |

#### D2 — Completion and receiver scope

The first store's prerequisites precede its observable writes. The second
store overwrites rows 4–7, so its completion also covers the cast. The
reload at row 8 depends on that completion. The first store's read can
still be outstanding at the reload. A chain through different byte subsets
cannot transfer the same proof to a third store.

An inferred dependency applies to the consuming issue. An explicit wait
covers subsequent issues on the named receiver. Payload and signal relays
preserve occurrence IDs. Unresolved aliasing, unproved start order and
history overflow can leave the result unknown. The independent single-store
control and the wait to the wrong receiver still expose the cast read.

#### D3 — Recover independent facts after control merges

For an unresolved branch without carried results, `Follow` marks the
entry alternative and arm. `Reaching::Join` adds a precise alternative
only when both arms reach the same structured join normally and their
outgoing facts agree. The comparison includes pending accesses, first
use, bindings, bounds and native history. An empty history and an
absent one agree. The join retains unmatched uncertainty and never
clears uncertainty inherited from earlier operations.

The proof applies within a serial loop visit. A loop inside an arm,
an abrupt exit or an opaque effect cancels the branch marker. Accesses
inside an unresolved arm cannot supply an independent witness.

#### D4 — Check that loop proofs survive changes in traversal order

`Reaching::Join` compares semantic facts and separately retains distinct
live frame links under the existing alternative cap. `CloseHeader` checks
each link against a nonsuperseded header on the same path and verifies
the induction value at each stride. `loop_partition.cpp` supplies the next
guard cut and phase constraints. An invariant single phase can use a
derived runtime stop. Multiple phases require a direct parameter to
express the feasible stop residues.

The proof returns all skipped exits and any continuation together.
Failure preserves the ordinary backedge. Recovery handles each actual
preheader arrival, including arrivals after loss of precision, and
discards prior memory evidence and loop results.

`tests/ut/cpp/dsa_execution_test.cpp` compares complete answers and
normalized byte windows with reversed successor order and delayed
arrivals. The alternative cap can still limit precision when distinct
proof histories compete for space. A fixed work budget can expire at
different points under different schedules.

#### D5 — Precision and cost

These checks used Ascend910, DSA-RP and Tile IR. The seeded reference
uses `Random(20261230)` for 600 loops with signed steps of magnitude 1–3,
literal or runtime stops, a head fence, a periodic cast and a one-off
fence. The final visit determines whether the cast still reads bytes
when the refill starts. The sample matched the baseline.

| Trace | Exposed | Excluded | Unknown |
| --- | ---: | ---: | ---: |
| Exposure | 119 | 0 | 12 |
| Exclusion | 0 | 374 | 95 |

All 493 definite answers agreed with the trace. Twelve of the 107 unknowns
missed trace exposures. All 108 signed runtime break and continue probes
also agreed, with 34 exposed and 74 excluded. Wrapping these probes in
a two-trip outer loop gave 108 unknowns. The nested control cases mark
a precision limit. The query alone does not classify the cause of each
unknown.

The seven- and eight-trip checks compared accelerated and ordinary
transfer against traces with signed strides, periodic exits and one-off
waits or jumps. Separate runtime traces covered zero and one trip.
Stable loops at 64, one million and one billion trips consumed equal
work. Exhausting the budget returned unknown with no endpoint or
window evidence.

All 13 native tests passed. The 18 Default pipeline controls used
input builders from `a4bbcf94`. Their pairs, costs and ordered windows
matched the pre-D1 R6 results. The additional R6 controls also matched.
The fragmented store used a whole-pair condition in both R6 and D5.
The production recognizer at `a4bbcf94` emitted paired windows for it.

All 28 PyPTO-Lib entries at `a2998c6` reached allocation under the
Default pipeline. All 232 function records matched the pre-D1 sample.
The recognizer emitted zero ordinary edges across 103 AIC/AIV functions.
Of those, 46 had nonempty static accesses with known pipes and bases.
The pre-lifetime probe selected the same 568 pairs in six functions as
R6, with 556 unknown, 12 excluded and zero exposed. Each of the six
functions returned at least one excluded write self-query, ruling out
whole-index budget failure for this sample.

For the 556 unknowns, same-pipe and self-query probes identified 77
pairs lacking at least one mapped endpoint and 32 with both endpoints
mapped but unresolved cause. The other 447 were unclassified. The
sample cannot distinguish all footprint, ordering and control gaps or
determine how many pairs survive lifetime filtering.

The native measurement alternates one MTE2 load and one V fill per
pair, each writing a distinct root and followed by a full fence. Set
`PYPTO_DSA_WORK_REPORT=1` for the execution test to collect the counts.

| Pairs | Charged work | Rejected cross-pipe queries |
| ---: | ---: | ---: |
| 8 | 1,173 | 128 |
| 16 | 3,365 | 512 |
| 32 | 10,821 | 2,048 |

`Work()` charges operations including checks of the growing first-use
history. The query count separately measures both directions across
the two sets of writes. All `2 × pairs²` comparisons were excluded.
The recognizer's candidate sweep can still have quadratic cost after
lifetime filtering. The worklist bound alone does not bound that sweep.

### Execution state after D5

The [S1–S4 measurements](dsa-rp-execution-state-plan.md) cover reference
traces, native endpoint and window checks, and the Default pipeline corpus.
Correlated alternatives can establish exposure. A bounded set of static sites
can exclude hazards even after the alternatives lose precision.

#### Completion across all paths

The shared check in `execution_native.cpp` certifies `system.bar_all` using
target, in-core worker, explicit ordering, backend support, arguments and
worker scope. Selective waits and inferred dependencies affect only the
correlated alternatives. Unsupported worker coverage, opaque control or
an unrepresented successor disables the independent proof for the function.

```text
before[entry] = reachable({})
before[p] = union(out[q] for q in structural_predecessors(p))  # p != entry
out[p] = unreachable                  if before[p] is unreachable
       = reachable({})                if p is a certified full barrier
       = add(before[p], site(p))      if p can issue a tracked access
       = before[p]                    otherwise
```

Union ignores unreachable inputs. More than 32 sites becomes all sites.
A full wait clears even that value. Reissue adds the site back. Separate
FIFO entries and queued bits preserve correlated dequeue order. The set
follows original edges, including zero trips, breaks, continues and
backedges. Recovery and acceleration shortcuts carry only correlated facts.
The set adds at most 34 strict changes per point. Both transfers charge
work. An unfinished index publishes no evidence.

After convergence, validate both access IDs and union the sets **before**
each incoming occurrence. An absent old site can turn `Unknown` into
`Excluded`. Presence alone cannot prove exposure. A conflict with an
exposure or candidate fails a test and returns `Unknown` without windows.
Completion does not restore first use, scalar bindings or generation.

All 600 original reference answers matched D5, including 107 unknowns.
An unconditional post-loop wait raised exclusions from 491 to 600.
A refill at 17 before the barrier can meet a read at 16 after it.
A mandatory tail barrier covers that read. A feasible bypass preserves it.

#### Repeated projections and witnesses

`CloseHeader` compares repeated stop restrictions on the same variable
and period as circular intervals. It clips identical residue sets and
drops disjoint phases. Partial overlap, incompatible period or arithmetic
uncertainty rejects the entire cycle. Ordinary transfer remains available.
Only a validated batch publishes exits. The continuation retains the
original periodic restriction.

For `range(0, n, 2)` with a head barrier and a read at `i % 4 == 0`,
the last read reaches a refill at stops 21 and 22. Stops 23 and 24 exclude
it. With an enclosing two-trip loop, `range(3, n, 2)` and `i % 4 == 3`,
the guard `n == 25` after both loops selects the final read at 23. Reusing
the residue recovered this exposure, reducing work from 13,875 to 6,067
and peak retained facts from 37 to 22. All 68 signed nested width cases
became definite.

A witness keeps a feasible guard, visit, storage generation, old occurrence,
pending receiver, incoming first write, paired byte ranges and baseline
order together. A reader under `p` and an overwrite under `!p` cannot form
a witness on one visit. A read can reach the next iteration's first write
when the recurrence ancestry establishes that order.

#### Continuation recovery

Both replay of immutable preheader inputs and late arrivals normalize joined
guards on a copy before recovery. An unmatched joined arm is ambiguous.
Saturated contributions retain their existing treatment.

Swapping a delay between the two bindings of `p` before an unresolved
`n % 2 == 0` diamond exercised both routes. S4 removed 24 extra ambiguous
replay contributions and preserved all 48 precise contributions. The 24
native solves had identical endpoint identities, orders and paired windows,
including the third-row store `[256,384) × [0,1024)` in both revisions.

Saturated headers and uncertain delivery still limit precision. A scoped
signal can order a known producer without clearing all recovery uncertainty.
The 16-alternative limit remains. The 18 Default controls retained their
pairs, costs and windows. Across 232 function records from 28 PyPTO-Lib
entries, the ordinary recognizer emitted zero edges. The static probe found
545 unmapped pairs and 3,286 mapped pairs, with 167 exclusions and 3,119
unknowns. These are separate stages of recognition.

### State and proof

Give a static access the identity (site ordinal, slot ordinal, direction).
An occurrence adds a visit and storage generation. Two expressions in a
return can share `global_order`. Two visits to one call can use different
physical storage slots. Both need distinct identities.

1. **Control.** Record parent-linked regions and successors during site
   collection. Include scalar definitions without a call site, a bypass
   for a missing else, a loop's entry, test, body, latch and exit, and
   actual return, break and continue targets. Bind yielded values to region
   results and loop arguments on their own edges. Only propagate a serial
   backedge for a proven successor on the same worker. Leave unsupported
   scheduling, calls or asynchronous protocols opaque where they matter.
2. **Transfer.** Start with no issued local work. Entry values may hold
   live data. Resolve required waits from the incoming state, then compare
   all inputs and outputs against that state before publishing any access
   from this issue. Keep per-receiver completion facts and sparse references
   to possible readers and writers. Store first-access facts by root,
   generation and covered bytes, separately from completion. Include
   untouched, fresh write, prior consumption and unresolved alternatives.
   Allocation alone issues no write. A tie consuming old bytes cannot
   initialize them. Preserve a carried generation across a loop edge.
3. **Merge.** Seed a loop header immediately from a reachable entry.
   An unseen backedge starts unreachable and contributes once reached.
   Defer only unresolved transfer inputs. If still unresolved at convergence,
   propagate unknown to stability before answering. Keep unknown separate
   from empty. Retire completed accesses for the affected receiver on each
   edge *before* taking the union of possible outstanding accesses.
   Intersect completion guarantees across reachable alternatives. Preserve
   compatible guard and visit facts for a witness. A fence never proves
   initialization. An opaque gap invalidates affected first-access and
   ordering facts. A later covering fence may settle completion alone.
4. **Query after convergence.** The merged facts filter candidates. Require
   one feasible execution with the old access, a fresh incoming overwrite,
   all intervening dependencies and waits, and the same bindings used for
   both endpoint byte proofs. Check that the target allows overlap and
   would require a handoff for shared bytes. Only then can missing baseline
   order prove exposure. Proving exclusion requires all alternatives or an
   independent covering proof. Incomplete evidence gives unknown. Never
   publish a penalty from a provisional state or feed it back into transfer.

Keep a bounded set of correlated alternatives alongside the merged facts.
Use one consistent environment from the prefix establishing first access
through the endpoints and any required exit. Only independent Boolean
inputs permit free choices. For example, two distinct SSA predicates
`x > 0` and `x <= 0` on the same value cannot both hold. Derive conditions
from feasible inputs and checked loop bindings, prove the needed fact for
all values or return unknown. Never invent a binding for a derived SSA
value. `Scalars::Evaluate` consults bindings before definitions. A predicate
computed in a loop may change between visits.
Use `VisitFacts` for the values actually needed by each occurrence.
Distinguish entry, adjacent visits, the last visit and older unknown history.
Check both the old visit's suffix and the successor's prefix, including
intervening nested exits. Bind an actual start and step, never a guessed
iteration number. A `break` can change the last executing visit. Only
reset first-access facts on proven generation changes.

### A nested acceptance case

Assume one worker, invariant Boolean `p`, independent inputs and a target
requiring a wait for this read and refill if their whole roots overlap.

```text
for i in range(2)
    for j in range(1)
        if i == 1      refill C
        if i == 0 && p read A
    if p               full completion barrier
```

| Change | Expected result for the read of A and refill of C |
| --- | --- |
| As written | No new order. The only path issuing the read also waits. The bypass has no reader. |
| Guard the barrier with `!p` | New order on `p = true`. The outer loop carries it across the inner singleton. |
| Zero or one outer visit | No joint execution. The inner loop creates no backedge of its own. |
| Replace the barrier with an opaque call that might wait | Unknown unless another proof decides the comparison. |

Also test a read followed by a conditional fence and an unconditional
refill. The bypass now contains a reader. A loop-head fence can cover the
next iteration while leaving a final read exposed to a refill after exit.

### Implementation sequence and gates

Paths below are relative to `src/ir/transforms/dsa/` unless qualified.
Each package uses nested controls from the start. X1–X4 checked the new
evidence independently before the switch at X5.

1. **X1. Program points and reference tests.** The shared traversal in
   `execution_control.cpp` and declarations in `execution_control.h`
   support optional control edges while preserving site ordinals.
   Adapt the small trace enumerator at production `a4bbcf94`,
   `tests/ut/ir/transforms/test_dsa_reuse_dataflow_reference.py`, into an
   independent test at the same path. Enumerate tiny paths, events and
   bytes with explicit waits. Group simultaneous slots and reset first use
   only for proven fresh generations. Check the nested example, opposite
   guards, early exits, two readers, WAW and same-issue operands. Verify traversal
   preserves site IDs and retains a barrier with no placed operands.
2. **X2. Bounded propagation.** Add private `execution_analysis.h` and
   `execution_analysis.cpp`, register the source in root `CMakeLists.txt`
   near line 204. Use a change-driven worklist over the control edges,
   initially with explicit waits and synthetic access facts in
   `tests/ut/cpp/dsa_execution_test.cpp` registered beside the footprint
   test in `tests/ut/cpp/CMakeLists.txt`. Recompute each transfer from
   its input. Compare and publish only its final output after removing
   completed accesses. Test an unseen backedge, carried values, an opaque
   gap before a first write and order-independent results within bounds.
3. **X3. Native ordering.** In the same analysis consume real operation
   slots and footprints. Define small A2/A3 predicates for common issue,
   readiness, release, resource overlap and required handoff on conflict.
   Record the lowering or target evidence and a negative control for each.
   Missing evidence blocks dependent positive results. Check scoped waits,
   mandatory aliases, scalar index dependencies and GM payload handoffs.
   A pipe ID, SSA lineage or GM descriptor use alone supplies no release.
   Keep GM interference separate from local DMA
   coverage. Unresolved caller aliasing blocks dependent positive claims.
   Check the two-reader and GM controls above, operand-free waits, an
   opaque `Submit` and placement-dependent `TFILLPAD`. Its aligned downstream
   store may still have exact bytes. Keep mode-dependent effects opaque.
4. **X4. Feasible witnesses.** Certify correlated guards, first overwrites
   and bound visits on the same control edges. Test contradictory predicates,
   early breaks, nonunit steps, a zero-trip bypass, an outer backedge through
   an inner singleton, loop exits, slot rotation and read-modify-write.
   Compare against X1 before
   emitting edges. Each positive needs one reference trace, each definite
   exclusion must hold on every trace. Require the exact expected verdict
   on supported cases so returning unknown throughout cannot pass.
5. **X5. Whole roots.** The lifetime sweep in `reuse_penalty_recognizer.cpp`
   uses `ExecutionAnalysis::Endpoints` to index exact accesses and possible
   first overwrites separately by space and pipe. It checks both directions
   with `Compare`. A single `Exposed` result supplies one unit pair. Unknown
   results have no fallback. Hard pairs stay separate, with independent
   pipeline-only evidence retained for diagnostics. The allocator tests
   are in `tests/ut/ir/transforms/test_dsa_execution.py`.
6. **X6. Partial bytes and placement.** `ExecutionAnalysis` retains exact
   partial ranges on the outstanding issue, subtracts consumed bytes from
   each first write and pairs the two on a feasible visit. `RecognizedReusePenalty`
   and `memref_dsa_adapter.cpp` carry the alternatives through to placement.
   `tests/ut/cpp/dsa_pipeline_adapter_test.cpp` checks gaps, swapped endpoints,
   one ordinary charge per unordered pair and separate pipeline diagnostics.

Expose comparison results and witness identities only to tests where needed
in `python/bindings/modules/testing.cpp` and `python/pypto/pypto_core/testing.pyi`.
Reuse the existing allocation-boundary helpers. No new public IR operation,
planner flag or per-placement execution analysis. At X5 and X6 update
the recognizer header contract and both languages of
[AllocateMemoryAddr](47-allocate_memory_addr.md) and the
[access design](dsa-rp-access-design.md) to match the active path.

### What changes in the sweep

The former sweep at `c991ad1d` compared static ordinals and required an
identical structured path. The current sweep uses this rule for each
eligible pair of endpoints, including reverse handoffs across visits.

```cpp
std::vector<dsa::PairedReuseWindow> windows;
if (execution.Compare(old.id, incoming.id, &windows) != Order::Exposed) return;
const auto pair = NormalizePair(old.interval, incoming.interval);
```

The sweep keeps at most 16 exact ranges per access and 16 alternatives
per partial pair. Containment can remove a redundant alternative. If
expansion exceeds the limit, no truncated prefix supplies a proof. A
separate whole witness can still establish a whole-pair condition.

At `c991ad1d` the default Ascend910 Tile pipeline still charges `(a, c)`
for both direct and fenced variants of production's
`test_vector_read_before_refill`. Both have a 672-byte cast read and
672-byte refill write. The fenced variant has an explicit `system.bar_all`
with zero slots. Require exposure only for the independent, unfenced
case under the stated target guarantees.

The index-dependent and unrelated-index variants both have unknown local
refill bytes with empty visit facts. The execution query verifies both
possible origins of the Boolean-to-index cast for a 7-row load from an
8-row tensor. Both bindings must give a whole overwrite. The scalar
dependency still orders the index-dependent case. The unrelated-index
variant can expose the read of A.

### Cost and precision limits

The [MLIR solver](https://github.com/llvm/llvm-project/blob/72c2ab43551790ab482d86bdb1440aed0a6ce886/mlir/lib/Analysis/DataFlowFramework.cpp#L145-L165)
revisits dependent points when facts change. The PyPTO implementation
uses that rule on the existing control edges. Each point holds a set
of reaching alternatives. A new alternative schedules its successors.
Entry seeds the loop header, the backedge adds facts, and a feasible
exit contributes to the continuation. The same loop transfer handles
native and synthetic issues. Only converged facts enter the sweep.

For `range(n)`, taking the body at `i` requires `n > i`, while normal
exit requires `n <= i`. The two constraints refer to the same runtime
parameter throughout the path. A zero-trip exit carries no new access.
One visit can witness an exit hazard. A handoff across the backedge
requires at least two visits. For `range((n + 7) // 8)`, a second visit
requires `n >= 9`. Signed steps and supported monotone INDEX expressions
use the corresponding inverse bounds.

On a backedge, rank the surviving issues and their waits together.
Compare pending receivers, exact bytes and producer facts by value.
When these facts recur on the same path, `LoopPartitions` checks which
induction values preserve the transfer. Reuse an invariant state up to
the next guard or footprint change. A periodic transfer preserves the
phase at exit. For example, a loop-head barrier and a read on even
iterations expose the last read at `n == 7` and cover it at `n == 8`.
The native test checks equal work for the same stable loop at 64,
one million and one billion visits.

A runtime trip count alone never forces an unknown state. The precision
limits apply to the facts. Each path class at a point represents up to 16
distinct alternatives or a single unknown summary. Each alternative has
up to 16 scalar bindings, 16 parameter constraints, 32 pending spans and
64 first-use roots. The work limit scales with the number of input records. Unsupported induction
expressions, unresolved `while` conditions and complex periodic bounds can
lose witnesses. If the analysis separately proves a counted loop reaches
its continuation, independent new accesses there can still produce a
witness after the loop's memory facts were lost. An early return, an
unproved step or a path-dependent DMA can prevent that proof.

Index the function once. Use explicit traversal frames and parent links
for structural nesting. Keep sparse shared root updates and fixed-size
per-receiver summaries. On proven completion-ordered chains with comparable
visits, represent a released prefix by its last position. Combine waits on
one trace by maximum, and guarantees across alternative traces by minimum.
Ordered issue alone cannot justify compression. Keep independent readers.

At each join, possible facts can grow and guarantees can weaken. Join
alternatives by union. Losing correlation is irreversible for the affected
proof. Bound retained alternatives, fragments and strict updates per point.
When a bound is exceeded, widen the affected facts to unknown and
propagate that change to successors. Never keep a truncated history as a
complete proof. Use deterministic worklist order. Set a function-wide
linear limit on examined records, including revisits, dependency lookups,
failed joins, guard checks and discarded alternatives. On exhaustion
discard the unfinished index and return unknown for the function. Avoid
copying maps per point and unrolling trip products. Precompute bounded
context and byte alternatives per occurrence. Each `Compare` must take
constant work, with no ancestor walk, graph replay, reader scan or
repeated scalar evaluation.

Require `O(N log N)` preprocessing and linear retained records for IR
and allocation input size N. Preserve the existing `O(N log N + E)`
sweep, where E counts examined occurrence pairs, including rejects, and can
be quadratic. Test work counters for deep nesting, wide joins and growing
trip counts. Compare both successful and exhausted cases to the reference.

## Recovering the production recognizers

Use the cases at `a4bbcf94` as acceptance tests. Production's
`RecognizeFromAccesses` in `src/ir/transforms/dsa/reuse_penalty_recognizer.cpp`
(line 502) combines a pair sweep with dedicated recognizers for particular
transfers. Its twelve origin labels describe ten ways to find direct
evidence and two pricing decisions. Keep the labels for comparison.
The new analysis asks one question for every supported pair of accesses,
independent of the operator names.

**For this execution, can a first overwrite of the new bytes issue while
an earlier access to the old bytes is still outstanding?** The operation
and storage queries supply the endpoints. The execution analysis decides
whether they can overlap. Only the placement adapter needs solver IDs.
For example, the same test applies to a matrix read followed by a refill
and to a sliced store followed by a vector write. Operator contracts
provide the effects. The storage query supplies the byte ranges for
each visit. A full barrier between the accesses can prove the required
order in either case.

| Production origin | How to recover the direct evidence | Control case |
| --- | --- | --- |
| `legacy` | Compare an earlier whole read or write with a fresh write. Include dependencies through scalar load indices. | An index derived from the completed cast removes its witness. An unrelated index leaves it. |
| `explicit_nd_store` | A store reads its local source and writes GM. Check those effects independently against the refill. | A proven GM payload handoff already covers the local read if they finish together. |
| `operand_roles` | Resolve actual payload, descriptor, tied result and workspace effects at the call. Reuse the same check for broadcast and supported gathers. | Passing a descriptor alone contributes no payload read. |
| `matrix_operand_refill` | A matrix instruction reads Left or Right. An MTE1 transfer writes a new root in that space. Use the actual operand and destination. | A covering fence removes the witness even when sizes differ. |
| `accumulator_fix` | FIX reads the old accumulator. Check the first executing MAD of the incoming generation for initialization and physical coverage. | A first MAD that consumes a live accumulator cannot be the fresh write. |
| `directional_whole`, `directional_windows` | Match an outstanding store read to a DMA, conversion or vector overwrite. Keep the exact exposed byte runs and their direction. | A later partial read can leave both sides of the earlier read relevant. |
| `dynamic_store` | Bind the old store and new load or fill to a feasible pair of visits. Resolve their views with those bindings. | One iteration cannot witness a backedge. A wait between the visits can close it. |
| `vector_read_refill` | Use an actual vector payload or workspace access before a prefetch on the next visit or after loop exit. | An unused scratch operand supplies no access. A fence at the loop head need not cover the last read at exit. |
| `mat_transfer_refill` | Pair an MTE1 panel read with the MTE2 write of the incoming Mat panel. Use the incoming load's layout even if its later consumer transposes it. | Split stripes must preserve gaps. A loop-carried pair also needs an executable successor. |

### Evidence needed to recover these cases

1. **Issue dependencies.** Follow the incoming operation's inputs, indices
   and guards to the definitions that reach this visit. A required scalar
   value can delay issue. Only a proven physical dependency transfers
   completion. Resolve GM interference locally first. Where two formal
   parameters might alias, request a disjointness fact valid for every
   possible caller, as in production's `caller_gm_disjointness.cpp`.
   Absent that fact or another proof, leave the comparison unknown.
   Keep the function analysis independent of the call graph implementation.
2. **Execution context.** Apply the same query to compatible branch
   arms, a proven successor on the same worker
   and the last executing visit before loop exit. Bind both endpoints,
   intervening effects and fences together. Include the old iteration's
   suffix and the new iteration's prefix across a backedge. An outer loop
   can carry a handoff around a single-trip inner loop. For a counted loop
   starting at 3 with step 2, `init_cond = (k == 3)` initializes at entry
   if the MAD executes there. `k == 5` is too late for that first access.
3. **Which bytes remain exposed.** Keep first overwrite and completion
   separate. A later access can replace an earlier candidate only on the
   paths and bytes it covers and with a proof of dominance for this
   comparison. For example, an MTE3 store reads `[0, 256)`, then another
   reads `[64, 128)`. With matching handoff rules and ordered completion,
   the first still contributes `[0, 64)` and `[128, 256)`. The second
   contributes the middle. Independent readers must survive separately.
4. **Paired windows.** Keep pairs intact through `RecognizedReusePenalty`
   and `memref_dsa_adapter.cpp`. Swap both windows when normalizing IDs.
   At each query and again per unordered pair, apply the 16-window limit
   to the final maximal pairs. Later covering witnesses can shrink this set.
   Whole-root exposure subsumes partials. Charge one unit for any overlap.
   Omit the record on true overflow or missing proof. An empty window list
   on a record means whole-root overlap to the solver.

For example, in `test_dynamic_store_keeps_paired_windows_from_each_visit`,
a store reads alternating rows of `result`. The next visit fills 32 bytes
of `fill`. In solver order `(fill, result)`, the two alternatives are
`([0, 32), [0, 32))` and `([0, 32), [64, 96))`. With `result` at zero,
placing `fill` at 0, 32 or 64 costs 1, 0 or 1 respectively. The middle
placement is the control for accidentally merging the rows.

### Keep pricing decisions separate

- `guarded_acc_store` increases the price of an existing accumulator
  handoff under additional execution conditions. Likewise, production
  gives some pipeline scratch handoffs a bonus on relaxation. Preserve
  the evidence for comparison. Retain the current unit weight and configurable pipeline
  weight (default 10).
- `mat_stream_overlap` extends a demonstrated transition to other members
  of the same streams. Production can charge a pair with no joint visit
  (`reuse_mat_transfers.cpp`, lines 238–251). Its concurrent Mat transfer
  and drain preferences also influence placement independently of a
  direct hazard. Evaluate these policies separately if measured overlap
  regresses after direct recognition is restored.

### Acceptance checks at the allocator boundary

Run the same inputs through each branch's default pipeline to
`AllocateMemoryAddr`, using Ascend910, DSA-RP and Tile IR. The following
sample uses the input builders in `tests/ut/ir/transforms/test_dsa_execution.py`
at `a4bbcf94`. Each cell lists the variants that emitted an edge for the
named pair among 18 sampled inputs. These checks measure recognition only.

| Case and pair | Production `a4bbcf94` | Redesign baseline `5d2ba7a5` | Current recognizer |
| --- | --- | --- | --- |
| `test_vector_read_before_refill` (a, c), including partial | direct, unrelated | direct, unrelated, index, fenced | direct, unrelated |
| `test_matrix_operand_refill_uses_actual_sites` (l0, l1), FP16 with and without a barrier | no barrier | none | no barrier |
| `test_vec_refill_distinguishes_workspace_from_payload` (incoming, workspace), 32 and 80 columns | 80 | none | 80 |
| `test_vec_payload_to_next_dma` (incoming, payload), row sum, 96 columns, repeat/fence/once | repeat | none | repeat |
| `test_vec_exit_reload` (payload, incoming), row sum, repeat/loop_head/loop_tail | repeat, loop_head | none | repeat, loop_head |
| `test_fix_to_initializing_mad_on_common_visit` (old, seed), unguarded, k == 3 or 5 | k == 3 | none | k == 3 |
| `test_fragmented_terminal_store_keeps_both_sides_of_later_read` (prior, following) | paired windows | none | whole pair |

The active recognizer matches the production column for these pair
decisions. For the 80-column workspace, the exact old writes are
`[0, 256)` and `[320, 576)`, each paired with the 64-byte refill.
For the fragmented store, the independent full read subsumes the
narrower row and gives a whole-pair condition.

Exercise nested execution from X1. Use the first two rows and their negative
controls for whole roots and the 80-column workspace for paired windows. Check
witnesses, translated window activation and multiplicity before comparing
placements. Investigate differences against the execution model. Production
can select the first accepted family for a pair, whereas collecting all
supported alternatives can expose additional relative placements.

## Related designs

- [MLIR dense forward dataflow](https://mlir.llvm.org/doxygen/classmlir_1_1dataflow_1_1DenseForwardDataFlowAnalysis.html)
  supports transfer functions at operations and propagation across control flow.
- [MLIR GPU barrier elimination](https://mlir.llvm.org/docs/Passes/#-gpu-eliminate-barriers)
  asks whether existing ordering already covers conflicting effects.
- [LLVM MemorySSA](https://llvm.org/docs/MemorySSA.html) models memory uses,
  definitions and joins. Finding a reaching definition alone misses
  outstanding readers.
- [LLVM AMDGPU wait insertion](https://llvm.org/docs/doxygen/SIInsertWaitcnts_8cpp_source.html)
  tracks outstanding hardware events. Its counter rules are target-specific.
- [MLIR-AIR](https://github.com/Xilinx/mlir-air/blob/bad7d6ebcd7b9e8bc86dfbf4940aad4b711692b6/mlir/lib/Transform/AIRDependency.cpp#L2179-L2229)
  intersects completion guarantees across alternatives, including zero trips.
- [TileLang-Ascend](https://github.com/tile-ai/tilelang-ascend/blob/196372dbc431774b1f02c9ad3a4b920972ce81cf/src/transform/ascend_sync_insert.cc#L1567-L1673)
  retains possible readers and checks guarantees for the actual producer.
- [Triton](https://github.com/triton-lang/triton/blob/7b35e54aea340b84b74a02c2cbf010e385bea89e/lib/Analysis/Membar/Dependencies.cpp#L164-L246)
  preserves allocation identity across waits and backedges. Here we share
  the index across queries and never insert a hypothetical wait.
