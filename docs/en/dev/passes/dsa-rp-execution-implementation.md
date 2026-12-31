# DSA-RP execution analysis implementation packages

This plan implements the [five-step design](dsa-rp-execution-state-plan.md#precision-revisions-after-s4).
The S4 baseline is the local tree on `c991ad1d`, including untracked sources.
Line numbers refer to that snapshot. Production files below are relative to
`src/ir/transforms/dsa/`, Python tests to `tests/ut/ir/transforms/` and
native tests to `tests/ut/cpp/`. Code fragments show proposed changes.

## Sequence and review

| Design step | Package and prerequisite | Deliverable |
| --- | --- | --- |
| 1 | I1 first | Independent reference results and proof checks |
| 2 | I2 after I1 | Effect coverage and first possible touch |
| 2 | I3 after I2 | Common proof for ordinary and recovered paths |
| 3 | I4 after I3 | Guard-safe projection of dead Boolean inputs |
| 4 | I5 after I4 | Checked domain operations without new splits |
| 4 | I6 after I5 | Experimental exact removal of scalar values |
| 4 | I7 only if I6 needs it | Separate experiment in exact branch reunification |
| 5 | I8 compares each completed variant | Adoption decision and remaining losses |

Keep I1–I5 independently reviewable. Capture a clean comparison point
after each accepted package. Keep I6 and I7 in separate local changes
until I8. Skip I7 when I6 passes without it or when histories differ
in ways reunification cannot fix. I8 still runs if both experiments fail.
No runtime mode switch, new public bindings, recognizer patterns, emitted
synchronization, solver changes, or increase in limits.

For each package, provide the failing or distinguishing input, opposite
control, before and after results, work and memory deltas, and any remaining
unknowns. The implementer, compiler reviewer and algorithms reviewer
check these against the criteria below before advancing. Preserve all
independently verified answers and placement coverage. Any withdrawal
requires a separate evidence-based decision. Never bless a failure by
updating an expected answer. Keep production changes out of a failed
experiment. Run the [focused commands](dsa-rp-execution-state-plan.md#verification-from-the-active-worktree)
after every implementation package and the broad commands at I8.

## I1 — Establish the baseline and make evidence observable

1. Save the head, tracked diff and contents of new sources, input
   revisions, target, toolchain and seeds with the measurements under
   `build/`. A commit ID alone cannot reconstruct S4. Re-run the native
   execution test and all three focused Python modules from this tree.
2. In `test_dsa_reuse_dataflow_reference.py:327–355,613–658` keep
   `_seeded_loops` draw order and IDs. Let `_native_order` accept an
   optional function signature while preserving defaults. In
   `test_dsa_execution.py:24–70` reuse `_edge(..., inspect=...)` on
   Ascend910 AIV Default, DSA-RP, Buffer IR disabled. Locate operations
   by role, use slot positions and capture raw order at
   `AllocateMemoryAddr` before matching normalized interval edges.
3. Derive answers independently using `_execute` and `_witnesses` or
   exhaustive bounded inputs. Check the step 1 load → cast → refill and
   fill variant separately. Require exposed and one cost-1 edge, then
   excluded and no edge with an intervening ALL. A fill's own write
   can mask a missing cast read. Include the exact
   `[128,192) × [0,32)` row-store control.
4. Extend `dsa_execution_test.cpp:43,220–277,786–860` and internal
   `ExecutionAnalysis` in `execution_analysis.h` and
   `execution_analysis.cpp:1789–1840`. Use the existing friend test
   adapter to observe the actual decision. Factor the production
   combination into a private result consumed by both `Compare` and the
   adapter. Retain the structural coverage bit in `Index` before the
   worklist is destroyed (cpp:1670–1711). Classify in the order below.
   Only a finite reachable summary can establish absence. Return unknown
   for incomplete or unmapped requests before invoking the correlated
   comparison.

```cpp
// Proposed private decision fields. Keep diagnostics out of state equality.
enum class SummaryStatus {
  Incomplete, Unmapped, Disabled, Unreachable, Overflow, Finite
};
struct Decision {
  Order correlated;
  SummaryStatus summary;
  bool absent;
  Order result;
};
```

A covered absence can turn unknown into excluded. A conflict with
a positive must yield unknown, clear windows and fail the test invariant.
An unfinished solve cannot expose endpoints. Inspect the correlated
answer, final answer, endpoint direction and paired windows separately.

**Exit.** Run each later regression first against S4. Keep failures in
the build report and land assertions with their fixes. Keep negative
controls in the suite. Check existing partial-window order dependence at
I1 using I8's permutations. If detected, isolate it as an aggregation
issue before accepting affected changes. Do not mix an aggregation fix
into scalar or recovery work. I1 must leave S4 behavior unchanged.

## I2 — Compute conservative effect coverage once

**Before.** `Worklist::Prepare` indexes reads and writes in the native
layout. Missing transfers can omit possible touches. A lexical first
write is unsafe if it depends on an incomplete index.

1. In `execution_native.{h,cpp}` next to `NativeExecution::Layout`
   (cpp:818–840), derive static coverage per original `OperationSite`.
   Inspect `OperationEffects` in `operation_effects.h:43–85` and
   `FootprintAnalysis::Describe` in `access_footprint.cpp:1563`.
   Classify separately whether local touches are exhaustively named,
   whether GM can be affected, and whether ordering or events can change.
   Include results, tied slots, views, workspace and carried aliases.
   A possible conditional access counts. Unknown bytes on a resolved
   base count against that entire base. Never synthesize an endpoint.
2. A missing transfer is eligible for the new local shortcut only
   with complete declared, non-ordering, supported local data effects.
   Unknown storage, unresolved aliases, unlisted effects, unsupported
   workers, opaque control and unresolved submission dependencies block
   the shortcut. A declared base cannot settle a conflicting alias.
   Preserve explicit ordering effects even on zero-slot operations.
   Distinguish a statically omitted data operation with verified
   coverage from failure during `NativeExecution::Visit` (cpp:840–861).
   Record the omission reason at the failing check. A missing layout
   entry or `opaque` bit alone cannot classify it. Failed alias,
   footprint, dependency, event or unclassified dynamic transfers retain
   global uncertainty even if their declared slots appear complete.
3. Extend `loop_partition.{h,cpp}:HasContinuation` and the bottom-up
   region scan at cpp:166–206 with fixed-size may-effect flags. Propagate
   child flags to parents once. Keep proven fallthrough independent.
   In `execution_analysis.cpp:1370–1455` index earliest possible touches
   by canonical physical base in site order. Include all reads before
   writes at a site. Track unbounded effects separately. Do not copy
   sets of roots into each ancestor. Keep synthetic layout handling intact.
4. Wire the conservative index into the existing lexical eligibility
   check in `Prepare`. Any additional uncertainty can veto a shortcut.
   I3 owns all new positive permissions. Charge new work through
   `Worklist::Charge`, including preparation outside the queue. Ensure
   native preprocessing cannot escape accounting by moving it under
   preparation or passing in a checked cost.

**Exit.** Check a prior view read, tied result, simultaneous read,
unknown workspace, global effect nested under a loop, and a disjoint
bounded root. Compare the represented layout and static eligibility
independently. No gain from an omitted transfer is allowed yet.
Identify any previously unsupported positive and adjudicate it with
I1's trace before continuing.

## I3 — Make recovery obey the ordinary proof rules

**Before.** `Recover` restores the preheader's `opaque_first` and
resets native history. Absent history can look like known empty history.

1. In `execution_analysis.cpp:1542–1589,1615–1645` use the same
   continuation rule for late arrivals and replay of saved preheaders.
   Normalize joined guards on a copy. Preserve the exact ordinary
   zero-trip edge. Suppress synthetic recovery for a proven empty body.
   Otherwise require a feasible entry and independent fallthrough.
   Reject unknown steps, invalid path-dependent DMA, early returns and
   opaque control when they invalidate that proof. Do not manufacture
   another ordinary successor just to make the two paths agree.
2. In `State::Opaque`, `Widen`, `Transfer` and `Site::FirstWrite`
   (cpp:309–329,1322–1368,1132–1158), distinguish global first-use loss
   from uncertainty confined to known roots. Drop unsupported loop
   bindings and pending evidence conservatively. Carry forward prior
   global loss and all relevant I2 flags. Factor one lexical eligibility
   predicate for ordinary and recovered states.

```text
may use extra first-write proof =
    supported acyclic write to a known generation and known bytes
    and no earlier possible touch or simultaneous read
    and no carried alias, multiple writers or global first-use loss
    and a certified covering wait for any gap that requires it
```

3. In `execution_native.cpp:309–355,485–545,600–745,840–861` represent
   lost writers, stores, deliveries and event tokens conservatively.
   Declare an internal history recovery helper in `execution_native.h`
   beside `NormalizeHistory`. Implement it in `execution_native.cpp`
   where `NativeHistory` is complete. Pass the incoming immutable history
   and I2 loss flags. Return a separate conservative history, preserving
   preheader losses. Reuse `truncated` and `gm_unknown` where they fit. Audit
   `Find`, `ScalarInputs`, `DataIssue`, `Dma`, `OrderingIssue`,
   `SameHistory` and `NormalizeHistory`. A root ALL can settle covered
   completion and GM obligations. It cannot restore tokens, provenance
   or freshness. Require an independent proof for an unaffected suffix.
   Include new flags in equality, recurrence, widening and observation.
   Unknown inputs to a proof must remain unknown at the observer.

**Exit.** Exercise the [recovery controls](dsa-rp-execution-state-plan.md#precision-revisions-after-s4)
in both pipelines. Check independent local prefixes with live and dead
results, preheader versus skipped-body stores or signals, overlapping
and disjoint reloads, scoped versus full waits, zero trips, breaks and
nested loops. Vary dead guards at 9, 10, 17 and 18 trips. Explain the
proof for each gain. Saturation alone must never enable a new proof.

## I4 — Project only proven-dead Boolean inputs

**Before.** `Choices` can leave bindings in `State::values` long after
their final use. Projecting too soon could let `Reaching::Join` pair
contradictory executions.

1. In `Worklist::Prepare` compute SCCs iteratively on all structural
   control edges. Topologically rank the components with minimum point
   ordinal as the deterministic tie breaker. Index maximum use rank
   per immutable Boolean input. Walk shared expression dependencies
   once in reverse dependency order. Include edge bindings at source,
   induction inputs, carries, returns, predicates, conditional effects,
   DMA, views, descriptors, attributes, and both arguments and dependencies
   of submissions. Retain any input with unproved use coverage. A cycle
   or opaque dependency must never be treated as a missing use.
2. In `execution_analysis.cpp:1479–1505` project the local copy after
   edge bindings and before the join, including accelerated and recovered
   arrivals only when structural reachability holds. Charge the bounded
   scan. Keep a binding unless target rank strictly exceeds every use
   and no outstanding fact needs it. Never project INDEX bounds, loop
   bindings or stored predecessors in this package.

```cpp
// Worklist::Propagate, immediately before input.Join
if (!state.guard && !ProjectDeadInputs(target, state)) return false;
```

3. In `Join`, `Follow`, `Advance`, `Process` and `Recover`
   (cpp:556–604,902–935,1542–1645) keep every binding while a guard
   is unresolved or joined. This includes choices made inside either
   arm. Pair only opposite normal exits of the same entering alternative
   and point with equal unprojected facts and `Frame::SameEvidence`.
   Preserve loss of feasibility on destructive uncertainty, abrupt exits
   or nested unresolved guards. A newly discharged precise copy can
   project on its next outgoing edge. Leave stored markers immutable.

**Exit.** Four and five dead Boolean guards must both preserve exposure.
For the following fragment between cast and refill, enumerate all 32
valuations. They all wait. S4 gives unknown and an exposure is forbidden.

```python
if p or (q and r and s and t):
    if p or q:
        pl.system.barrier(pipe=pl.PipeType.ALL)
else:
    if not p:
        pl.system.barrier(pipe=pl.PipeType.ALL)
```

Remove `and t` for definite exclusion, invert both inner tests for a
genuine bypass, and repeat with a delayed arm introducing a new input.
Also run the modulo guard, derived alias, next-visit, opposite-arm and
DMA controls in design step 3. Check projection idempotence, reversed
successors and I3 under changed saturation. Measure long guard chains.

## I5 — Make bound operations exact or explicitly unresolved

**Before.** `Bound::Intersect` collapses `Clip` failure to false.
An unsupported operation must leave the path possible. This package
keeps the existing scalar representation and does not add partitions.

1. Audit every caller of `Clip`, `Intersect`, `Refine`, `Restrict` and
   `LoopTest` in `execution_analysis.cpp:130–185,670–742,902–935,1250–1308`.
   Stage the entire bounded collection, including `State::Interval`
   insertion (cpp:505–514), endpoint edits and later exclusions.
   Validate endpoints, period, origin and width with checked arithmetic.
   Commit only a proven nonempty result. Failure must leave equality,
   entries, order and remaining binding slots unchanged. Charge copies.
   Preserve the three outcomes at every boundary.

```cpp
// Schematic Refine path. The temporary owns all mutations.
auto trial = state;
auto* bound = trial.Interval(parameter);
if (!bound) return std::nullopt;
auto feasible = bound->Clip(low, high);
if (feasible && *feasible) state.bounds = std::move(trial.bounds);
return feasible;
```

2. On proven emptiness prune the corresponding control edge. For a
   DMA outside the legal domain retain the existing conservative
   transfer. Never use invalid DMA to prove exclusion. On uncertainty
   preserve the original constraints, record unresolved feasibility
   and disable any dependent definite result. In `CloseHeader`
   (cpp:752–900) stage all projections locally. Decline the entire
   acceleration on failure and use the ordinary backedge.
3. Before replacing prior bounds with current ones prove that each
   current domain is a subset of its predecessor's along the actual
   cycle, including residue bands. Use a sufficient checked test and
   decline unsupported cases. Reuse this check for I6. Keep comparisons
   bounded and charge failed attempts.

**Exit.** Compare against explicit small signed domains for empty,
singleton and periodic intersections. Exercise signed extrema,
descending strides and repeated projections. Fail a restriction with one binding slot
left, then successfully use that slot for a different input. Repeat for
an existing bound and both `while` edges. Check every skipped exit
against unaccelerated traces for short runs. Preserve the stable long-loop
work controls. Isolate any change caused by fixing uncertainty here.

## I6 — Experiment with exact scalar exclusions

**Before.** A hole inside an interval makes the negative arm unresolved.
Splitting a whole execution history for each gap can saturate a class.

1. In `Bound` add a bounded sorted set of distinct excluded INDEX
   literals. Start experiments with capacities 1, 2 and 4, holding all
   existing caps fixed. Measure actual state size, peak storage, charged
   work and restored answers. Select the smallest adequate capacity
   from the measured trade-off. Do not select by fixture ID or trip count.
2. In `Restrict` handle direct immutable INDEX inputs and checked literals
   in either operand order. Compute both arms from the original domain.
   For equality intersect with the singleton and delete that point from
   its complement. Swap for inequality. Preserve the residue predicate.
   Canonicalize after every restriction, removing irrelevant holes,
   clipping endpoints past exclusions and detecting singleton or empty
   results in work bounded by the hole count. No interval enumeration.
3. Stage both results before advancing either edge for `if` then/else
   and `while` body/exit (`Follow`, cpp:916–966). For an unresolved
   while condition maintain ambiguity. On failed removal restart both
   from the original using I5's conservative rules. Retain
   previous holes and any independently provable singleton. A remaining
   unknown arm follows the unresolved guard path. Reject partial updates.
   Preserve `Advance` scheduling, edge bindings, frame links and charging.
4. Update `Evaluate`, `Materialize`, state equality and the I5 cycle
   checks to include exclusions. Revalidate each changed phase, including
   removal of the final admissible stop. A min/max envelope alone cannot
   prove either feasibility or subset. Keep different scalar environments
   separate even when their memory histories happen to match.

```text
n in [-4,4], n != 0    one bound with excluded {0}
then n == 1             singleton {1}
then n == 0 instead     empty
```

**Exit.** Require the equality-prefix exposure, both signs of stride 3
and the 16 quadrant controls in design step 4. Check capacity and
capacity plus one, duplicates, extrema, reversed comparisons, seven
through nine sparse guards, four literals across a live Boolean, mixed
ordered cuts and the nonlinear-loop family. Use the same rule across
arbitrary nesting. More precise scalar facts can still cause overflow
at a later point. If a valid result is lost, withhold I6 and identify
the first divergence before considering I7.

## I7 — Optional experiment in exact reunification

Proceed only if I6 shows redundant alternatives reaching a common
structured join. Keep I6 measurements unchanged as a comparison.
Do not globally union unrelated scalar environments.

1. First admit only a statically single invocation. In `Prepare`
   certify a unique straight-line entry chain from function entry to
   the split, without choices, joins, cycles or synthetic arrivals.
   Require two disjoint straight-line arms, one normal join and no
   other incoming edges at that join. Allow an empty arm. Reject nested
   splits, abrupt exits, opaque control and uncertain ownership. Use
   graph degrees and region ownership once. A single observed arrival
   cannot certify finality.
2. Require one precise entering state, no extra choice expansion,
   and exact arm restrictions. Otherwise use ordinary propagation.
   Associate one two-slot buffer with this unique split. Mark a proved
   infeasible edge complete immediately. Evaluate each feasible arm
   once through the existing queue, saving its terminal contribution
   instead of publishing to the join. An empty arm delivers directly.
   Each admitted arm has exactly one route to the buffer and no dependency
   on the join. A transfer losing precision still delivers its result.
   At two completed slots release one exact combined state if justified,
   otherwise release each feasible contribution once in stable edge
   order. No re-execution. Budget exhaustion invalidates the solve.
   An unfinished active buffer at queue drain invalidates the solve
   and fails an invariant test.
3. Keep all intermediate observations and structural propagation.
   Coalesce only before the join publishes to successors, after both
   contributions are final. Compare complete non-scalar facts, frame
   evidence and all other scalar facts. Require exact recovery of the
   original scalar domain with no unresolved guards. Otherwise deliver
   the original alternatives once. Charge buffering, comparisons and
   failures. Never retract facts or mutate predecessor links.

**Exit.** Demonstrate that a conditional wait on an empty history
can reunify, while a wait with a pending reader on one arm cannot.
Check absent, delayed and reversed arms, an enclosing loop, abrupt exits
and the opposite-sign quadrants. Prove progress and a fixed bound on
storage and additional transfers. If a protocol cannot meet these
conditions, skip I7 and leave any regressing I6 variant disabled.

## I8 — Decide from differential results

Run the [full verification sequence](dsa-rp-execution-state-plan.md#verification-from-the-active-worktree)
and the [corpus probe](dsa-rp-execution-state-plan.md#reproducible-corpus-comparison)
using `dsa_execution_probe.py` and PyPTO-Lib `a2998c6`. Keep separate
S4, I1, I2, I3, I4, I5, I6 and optional I7 records. Compare each to both S4 and
its immediate predecessor. Report missing fixtures explicitly. Rebuild
missing generators in the reference tests and verify their identity
before crediting a historical count.

| Check | Evidence required |
| --- | --- |
| Correctness | One feasible trace or checked symbolic witness per new exposure. Exhaustive coverage or independent proof per exclusion. No contradictory proofs. |
| Precision | Per-ID comparison of 600 original and 600 fenced, 476 signed-width, 216 jump and 144 arrival-order cases. Revisit all 107 original unknowns, including the 12 missed exposures. |
| Generality | Reserve unseen combinations of nesting, signed strides, branch order, alias direction, waiting pipe, generation and partial windows for reviewer validation. Pair with opposite outcomes. |
| Integration | 18 production controls from `a4bbcf94`, 28 corpus entries, 232 function records and 3,831 raw ordered pairs. Separate unmapped, unknown, excluded and exposed. Report by function and identify selection or lifetime changes. |
| Resource limits | Keep 16 alternatives per class and 32 summary sites. Compare charged work, time, retained facts, peak bytes, rejected comparisons and local versus inherited saturation. Keep the existing function budget. |

Record keys by input ID, function, site, slot and direction at both
ends. Compare endpoint eligibility, correlated order, coverage proof,
final order, cost and canonical paired windows. A broader verified
witness may subsume a window. Require evidence for each change and
preserve placement coverage. Total counts can hide regressions.

- In `dsa_execution_test.cpp:220–277,400–463,861–889` require semantic
  agreement on the same graph with sufficient budget under reversed
  and delayed arrivals. At production order measure completion work W.
  Test W and W−1 with prefilled windows. On exhaustion expect unknown,
  empty windows and no endpoints. Compare debug and warning runs.
- At `execution_analysis.cpp:AddWindow`, `CompareCorrelated` and
  `reuse_penalty_recognizer.cpp:100–216` check both orientations and
  orders of the 17 incomparable windows and later covering pair in
  design step 5. Require exactly 16 maximal pairs in either order at
  query and interval levels. Check genuine overflow, whole coverage
  and windows from incompatible visits. Synthetic queries return
  `Candidate` before `AddWindow`. Exercise actual native partial exposures
  or extract the production query accumulator and normalized-pair merge
  into internal helpers called by production and by `dsa_execution_test.cpp`
  and `dsa_pipeline_adapter_test.cpp`. Include the caller's sticky overflow
  decision along with insertion. If S4 fails this gate, a separately
  reviewed aggregation fix is a prerequisite for affected adoption.
  Continue independent experiments and report the blocker explicitly.
- Keep cases 552 and 305 as residual diagnostics. Move the late wait to
  the final read, add a post-loop ALL, vary the guard position and add
  an unrelated trailing equality. No fixture-specific selector or
  restricted replay. Keep the three stable trip-count controls at
  equal work. A lost witness in a superseded class is a precision loss.
  A completed observation in a different class must still be considered.

**Decision record.** For each variant report adopt, revise or defer,
the exact first divergent input and reason where applicable, and
remaining unsupported cases. Hold on any wrong definite, unexplained
loss, schedule dependence or resource breach. Keep preprocessing within
O(N log N), execution storage and charged solve work linear in IR and
graph records, and each comparison bounded. Account separately for the
O(N log N + E) lifetime sweep and up to O(E) candidate and output pairs
for E attempted comparisons. No per-query control graph traversals.
If residual lost hazards warrant a separate positive analysis, submit
its evidence and cost for a new design review. This plan ends at the
measurement decision.

## Implementation decisions

The reference build used GCC 15.2, Python 3.12 and Ascend910 AIV,
Default, DSA-RP and Tile IR. The baseline includes the local S4 sources.
The 600 original cases and their fenced counterparts use seed 20261230.
Counts below refer to ordered queries, before lifetime filtering.

- **I1 adopted.** The private decision records the correlated answer,
  availability of the structural proof, proven absence and final order.
  Only a reachable finite summary proves absence. Raw cast reads and
  normalized penalties are tested separately.
- **Window aggregation adopted separately.** The 17th partial pair
  previously made overflow permanent. A later witness covering the first
  two pairs reduced the correct result to 16. Both the query and the
  interval merge now retain actual paired witnesses on provisional
  overflow. At most 17 covering-first scans select maximal pairs.
  Whole-root evidence supersedes partials. True overflow yields unknown
  at query level and suppresses the interval record at merge level.
- **I2 adopted.** The first-touch index includes omitted operations,
  resolving aliases through the same storage query as byte analysis.
  Both sets of reads precede writes at a site. Loop summaries propagate
  fixed-size flags for local storage, unbounded touches, GM, ordering
  and unsupported effects independently of fallthrough.
- **I3 adopted with one proof withdrawn.** Ordinary and recovered paths
  both require evidence for first use. A root ALL can settle completion
  and GM dependencies. It cannot establish writer provenance, replace
  an event token or undo an earlier touch. Recovery checks entry and
  fallthrough separately and leaves zero trips to the ordinary exit.
  The independent load, cast and refill now expose after all four local
  prefixes with a root ALL, and after the syncall prefix at 9, 10, 17
  and 18 trips with either guard. Fencing the handoff excludes it.

The new one-store-per-iteration control has a real handoff after the
loop. It exposes at 9 trips and becomes unknown at 18. The previous
continuation discarded the history needed to justify skipped DMA,
dependency and event checks. The same shortcut incorrectly granted
proof after a ninth store in one iteration or a failed event. Withdrawing
the shortcut loses the one-store witness at saturation. Restoring it
requires an independent proof for the skipped transfers. Static store
count alone cannot cover the incoming history and later visits.

**I4 adopted.** Topological ranks of strongly connected components keep
loop uses live across every visit. Propagation removes a dead immutable
Boolean only on an incoming copy whose guard is discharged and feasibility
is precise. The five-input all-wait example stays unknown. Removing the
fifth input proves exclusion and reversing the inner tests exposes a bypass.
For 4, 5, 16, 32, 64, 128 and 256 successive guards we tested an open
suffix, a fenced suffix and two complementary waits through an alias or
on different visits. All 28 answers are now definite, with six new
exposures and twelve new exclusions. At 256 dead guards the open
case dropped from 71,116 to 25,795 charged units and from 17 retained
facts at one point to one. The indexing cost also applies when Boolean
parameters exist but do not help reduce alternatives.

**I5 adopted.** Scalar restrictions distinguish an inhabited set, an
empty set and an unrepresentable result. Only the first commits.
The complete set of bounds is preserved when a slot is unavailable,
a second DMA axis fails or an endpoint operation is unresolved.
Periodic acceleration checks containment against each predecessor
on the cycle. Failed projections return to ordinary propagation.
Tests include direct small signed domains, stride ±3 at both signed
limits, last-slot rollback, two possible inputs on each while edge
and a deliberately unresolved modulo comparison.

### Resource and adoption record

For each build, all 1,200 seeded solves completed. The 600 original
answers stayed at 119 exposed, 374 excluded and 107 unknown. All 600
fenced variants were excluded. Peak retained facts at one point stayed
at 22, with a maximum class count of 17 including saturation. Work units
include newly charged preprocessing and failed operations. Times and
peak process RSS include the Python harness. They are single-run
observations under concurrent builds and tests. The last column gives
the payload size of one element in the dynamic bounds vector.

| Variant | Charged work | Largest solve | Seconds | RSS (KiB) | Bound (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S4 | 2,962,790 | 8,494 | 20.40 | 273,408 | 48 |
| I1 | 2,962,790 | 8,494 | 20.40 | 267,264 | 48 |
| Window fix | 2,962,790 | 8,494 | 20.23 | 265,728 | 48 |
| I2 | 3,014,390 | 8,538 | 20.37 | 271,872 | 48 |
| I3 | 3,014,248 | 8,543 | 20.39 | 273,408 | 48 |
| I4 | 3,894,640 | 9,282 | 21.00 | 267,264 | 48 |
| I5 | 4,306,100 | 10,397 | 20.50 | 274,944 | 48 |
| I6 capacity 1 | 4,325,008 | 10,456 | 20.70 | 262,656 | 64 |
| I6 capacity 2 | 4,325,008 | 10,456 | 20.76 | 265,728 | 72 |
| I6 capacity 4 | 4,325,008 | 10,456 | 20.82 | 270,336 | 88 |

`State` itself stayed at 256 bytes. With 16 populated bindings the
element payload per vector rises from 768 bytes to 1,024, 1,152 or
1,408 bytes. This calculation excludes spare capacity, allocator
overhead and temporary vectors used during staging. The measured RSS
does not isolate the analysis heap.

**I6 deferred at all capacities.** On 142 scalar probes each variant
gained six exposures and one exclusion but lost six verified exposures.
The first loss is the guard `n == 0` followed by the nonlinear loop
at 11 trips. The same loss persists through 16 trips. At 13 trips the
header's recurrent class rose from 13 to saturation at 17. Both
endpoints disappeared in those six cases and their fenced controls.
The six fenced answers survived via the independent absence proof.
All 16 quadrants and 16 bounded stride controls passed. Eight unbounded
nested stride controls remained unknown. No limit was increased.

**I7 skipped.** We repeated the nonlinear loop with a pending cast
before the conditional ALL and separately with a conditional scratch
write in place of that wait. Both variants expose at 11, 13 and 16
trips on I5. I6 with four exclusions returns unknown for all six.
In one case only the waiting arm retires the cast. In the other only
the writing arm changes the writer and first-use history. Neither join
can recover a single exact state. The later split is inside the loop
and cannot meet the single-invocation requirement. We kept I5 and
retained both cases as regression controls.

**I8 verification.** The 107 remaining seeded unknowns include twelve
missed exposures. The first local saturation was at an exit for 84,
at a header for 14 and in the suffix for nine. Cases 305 and 552
remain unknown. Pinning the bound before entry restores exposure.
A post-loop ALL proves exclusion. A wait at the last read never exposed
a hazard in the controls. The analysis still uses the original
16 alternatives per class and 32 summary sites.

The reconstructed width, jump and arrival-order matrices match the
archived parameter rows and answers for 476, 216 and 144 cases.
These are reconstructions. The original generator source was unavailable.
I3 removed incoming eligibility on 50 seeded and 290 reconstructed
queries, all unknown or excluded. No previously exposed pair or paired
window was lost on these matrices. All 18 production controls from
`a4bbcf94` retained their pair, cost and windows.

The PyPTO-Lib corpus at `a2998c6` has 28 entries and 232 function
records. All 3,831 ordered queries matched S4 by function, site,
slot and direction. There were 545 unmapped, 3,119 mapped unknown,
167 excluded and zero exposed. Endpoint eligibility and proof records
also matched. This corpus provides no evidence of a gain in ordinary
penalties. The positive controls above test that path separately.

By default the reference suite runs a sample of each reconstructed
matrix. From the configured worktree, run all 836 cases with

```bash
PYPTO_DSA_FULL_MATRICES=1 python -m pytest -q tests/ut/ir/transforms/test_dsa_reuse_dataflow_reference.py -k native_loop_matrices
```
