# DSA-RP reuse recognition principles

**Design proposal.** For a fixed lowered function, **would sharing storage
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
accesses disjoint. The proposed recognizer would preserve the two ranges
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

### Straight-line rule for whole buffers

Start with two distinct, legally reusable roots in one straight-line
region. Require a known, full, write-only first access to the incoming
root. The witnessing old access must also cover its entire root. For
example, a read of only `[0, 32)` in a 64-byte A cannot justify a penalty
for a 32-byte B placed at A + 32. Defer that case to paired windows.
For a tied read and write, account for the old data consumed. Skip a
first read, partial initialization or ambiguous tie in this first version.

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

One positive witness establishes the ordinary whole-pair penalty.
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

### Extending to control flow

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
Record independent hazard evidence separately for diagnostics. Do not
also charge the ordinary unit weight for that same pipeline-only pair.

## Diagnostic prototype before address assignment

The private testing hook `_collect_dsa_pending_accesses` runs on one
function captured before `AllocateMemoryAddr` with the DSA-RP planner.
It leaves the IR, recognizer, penalties and allocator unchanged. It asks a
weaker question than the placement proposal above. Which earlier accesses
might still be using storage when this pipe issues? For example, a read
under `p` can survive the join and reach a refill guarded by `!p`. The two
operations cannot actually execute together on that path.

`execution_dataflow.cpp` uses one bit per site, slot and direction. It
unions reachable predecessor rows until stable, then observes each site
once after applying guaranteed handoffs and before adding all its effects.
It compares three runs with identical access IDs.

| Run | Completion credit |
| --- | --- |
| `issues` | None. This gives an upper bound for the indexed effects. |
| `direct` | A2A3 automatic synchronization for a root-level Vec load and its unconditional V consumer with matching exact footprints and no possible intervening overwrite. |
| `synchronized` | Also scoped barriers and uniquely matched static pipeline flags on a single AIC or AIV worker. |

A signal saves the accesses that may survive a source drain, including
the effect of earlier waits. New issues enter every saved row. A wait
intersects the receiving pipe with the saved row. A missing signal supplies
all bits, giving no credit. Reused slots, dynamic aliases and loop flags
limit matching. Unlisted effects disable flag matching. Explicit flags
disable inferred automatic handoffs. Unknown footprints retain possible
accesses. Opaque schedules and submissions make coverage incomplete.

The hook returns little-endian bit masks indexed by access ID. Its
64 MiB limit covers dense solver rows per run. A budget failure yields
`over_budget` and no observations. State can grow quadratically with
static program size. The offline benchmark reports solve and observation
time together, excluding indexing and pair enumeration. It counts unique
same-space allocation pairs after filtering lifetime interference and all
strict separations. WAR and WAW count individual witnesses. These numbers
are insufficient to establish feasible byte overlap or predict stalls.

To reproduce the measurements, set `LIB` to a pypto-lib checkout. Run each
entry in a separate process from the built PyPTO tree.

```bash
export PYTHONPATH="$PWD/python:$LIB:$PYTHONPATH"
probe=tests/benchmarks/dsa_execution_dataflow.py
PYTHONPATH="$PYTHONPATH:$LIB/examples/intermediate" python "$probe" rms_norm rms_norm
PYTHONPATH="$PYTHONPATH:$LIB/models/deepseek_v4_flash_dspark" python "$probe" hc_head hc_head_test
PYTHONPATH="$PYTHONPATH:$LIB/models/deepseek_v4_1_flash" python "$probe" expert_shared l2_expert_shared --target a5
```

## First implementation boundary

Start in `src/ir/transforms/dsa/reuse_penalty_recognizer.cpp` with
straight-line whole-buffer WAR and WAW. Retain the existing indexed
candidate sweep and public solver contract. A compact completion index
can answer which accesses remain outstanding without copying a set at
every instruction. Keep one index for the function so dependencies across
memory spaces remain visible. Emit pairs within each space only.
Apply the rule inside a straight-line loop body for a single visit.
Preserve the existing separate check across consecutive iterations
until the analysis covers loop backedges.

Today `CompactSummary` (line 396 at `5d2ba7a5`) keeps a terminal access
per pipe and the sweep (line 537) checks the pipe and statement positions.
Retain ordering sites before `RecordCall` drops empty operand lists
(line 360). The proposed sweep consults `before[v]` as well.
On a certified completion-ordered chain, store
the largest completed position per chain in each set and take componentwise
maxima for unions. Position zero means none. Keep the final relevant
access per root and chain when it covers the same bytes and has the same
handoff rules. Otherwise preserve distinct evidence or leave the comparison
unknown. Ordered issue alone cannot justify this compression.

For a fixed number of chains, building these summaries takes linear work
in issues and recorded dependency edges. Keep the current
`O(N log N + E)` sweep, where N includes the indexed input and E counts
candidate relations examined, including rejected ones. E can be quadratic.
Avoid searching the graph per pair or enumerating all earlier accesses
again per candidate. Defer cases that require unbounded summaries.

Use production commit `a4bbcf94` as a reference. Its
`src/ir/transforms/dsa/reuse_execution_order.h` distinguishes reachability
from completion. Its `tests/ut/ir/transforms/test_dsa_reuse_dataflow_reference.py`
enumerates small paths and bytes independently of the optimized analysis.
Compare witnesses against that kind of reference before adding branch
joins, loop-carried reuse and paired windows. Include the two-reader
example above, a write-only predecessor, a fenced control, opposite guards,
zero and one trip, and a partial overwrite leaving a gap. Keep analysis
work bounded and avoid a fresh graph walk for every pair or placement.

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

### What the straight-line rule still needs

1. **Issue dependencies.** Follow the incoming operation's inputs, indices
   and guards to the definitions that reach this visit. A required scalar
   value can delay issue. Only a proven physical dependency transfers
   completion. Resolve GM interference locally first. Where two formal
   parameters might alias, request a disjointness fact valid for every
   possible caller, as in production's `caller_gm_disjointness.cpp`.
   Absent that fact or another proof, leave the comparison unknown.
   Keep the function analysis independent of the call graph implementation.
2. **Execution context.** Extend the same query from one straight-line
   visit to compatible branch arms, a proven successor on the same worker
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
4. **Paired windows.** Preserve each proven pair of runs through
   `RecognizedReusePenalty` and `memref_dsa_adapter.cpp` (lines 166–177
   at `5d2ba7a5`). Today the adapter sums weights and drops the opportunity
   to pass windows. Normalize the two buffer IDs and swap their windows
   together. Collect alternatives for the same unordered pair, charging
   one unit if any alternative overlaps. A proven whole-pair condition
   subsumes narrower alternatives. No witness means no record. An empty
   window list on a record already means whole-root overlap to the solver.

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

| Case and pair | Production `a4bbcf94` | Redesign baseline `5d2ba7a5` |
| --- | --- | --- |
| `test_vector_read_before_refill` (a, c), including partial | direct, unrelated | direct, unrelated, index, fenced |
| `test_matrix_operand_refill_uses_actual_sites` (l0, l1), FP16 with and without a barrier | no barrier | none |
| `test_vec_refill_distinguishes_workspace_from_payload` (incoming, workspace), 32 and 80 columns | 80 | none |
| `test_vec_payload_to_next_dma` (incoming, payload), row sum, 96 columns, repeat/fence/once | repeat | none |
| `test_vec_exit_reload` (payload, incoming), row sum, repeat/loop_head/loop_tail | repeat, loop_head | none |
| `test_fix_to_initializing_mad_on_common_visit` (old, seed), unguarded, k == 3 or 5 | k == 3 | none |
| `test_fragmented_terminal_store_keeps_both_sides_of_later_read` (prior, following) | paired windows | none |

Start with the first two rows and their negative controls. Then add
static windows, followed by guarded and loop-carried visits. Check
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
- [AscendNPU IR auto-sync](https://ascendnpu-ir.gitcode.com/en/developer_guide/features/auto_sync.html)
  separates finding conflicts and reasoning about order from selecting
  events and emitting synchronization. DSA-RP only needs the analysis.
