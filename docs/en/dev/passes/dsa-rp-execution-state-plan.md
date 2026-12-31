# DSA-RP execution state implementation plan

See [Precision revisions after S4](#precision-revisions-after-s4) for the revised five-step design.
See the [implementation packages](dsa-rp-execution-implementation.md) for dependencies, file changes and acceptance tests.

**Status** — S1 through S4 results after D5. The [recognition principles](dsa-rp-recognition-principles.md#execution-state-after-d5)
describe the two facts. S1 implements independent exclusion. S2 measures
where the correlated analysis loses precision. S3 handles repeated residue
projections. S4 normalizes joined guards before continuation recovery.

The examples use the Ascend910 DSA-RP Tile path. C++ source paths are
relative to `src/ir/transforms/dsa/`. Line numbers locate the D5 version.
Keep the operation and footprint contracts, solver, lifetime sweep, costs
and emitted synchronization unchanged. Keep the existing 16 alternatives
per visit class. No new public interfaces or per-pair graph walks.

## Baseline before S1

1. Build the current worktree with the commands below. Record the revision,
   local diff including new files, target and input versions. Use the same
   inputs at each gate. Keep generated measurements in the build tree.
2. In `tests/ut/ir/transforms/test_dsa_reuse_dataflow_reference.py:591`
   factor the existing seed 20261230 generator without changing draw order.
   Save each input and expected answer by case number. Compare individual
   answers across revisions. The current count floor alone can hide losses.
3. Retain the 600 original cases and add variants with an unconditional
   `pl.system.barrier(pipe=pl.PipeType.ALL)` immediately **after** the loop,
   before the final guard. Baseline results on the originals are 119 exposed,
   374 excluded and 107 unknown, including 12 missed exposures. On adding
   the fence, 491 are excluded and 109 unknown. Those 109 include all
   original unknowns plus two originally exposed cases, zero-based 88
   (`range(2, n, -3)`, n = 1) and 403 (`range(3, n, 3)`, n = 5). Keep
   all 109 identifiable even if the unfenced answers later improve.
4. Save endpoint identities, orders and sorted pairs of byte windows from
   native tests in `tests/ut/cpp/dsa_execution_test.cpp`. The Python order
   helper alone cannot check windows. Record `Complete()`, `Work()` and
   the separate cross-pipe comparison counts for 8, 16 and 32 write pairs.

## S1 — Recover full-barrier exclusions

### S1.1 — Certify barriers and control coverage

In `execution_native.cpp:432–458,490–510,784–804` factor one shared check
for a native full wait. Use it both in the existing transfer and when
preparing static metadata. Preserve the native target, in-core function,
backend support, explicit ordering, operation identity, argument and
worker checks in `NativeBuilder::Build` and `OrderingIssue`. A successful
check certifies the wait independently of visit bindings. Keep the existing
history updates in the native transfer. Do not infer completion from an
empty access list, an unsupported operation or a receiver-specific wait.

In `Worklist::Prepare` (`execution_analysis.cpp:1218`) validate the
structural graph once. Audit `operation_effects.cpp:476–610`, especially
`PushLoop`, which can omit the recurrence of a nonserial schedule. Initially
disable the additional proof for the function on opaque control, unsupported
worker coverage or an unrepresented successor. A later barrier cannot
restore that permission. For synthetic tests use only an unconditional,
certain ALL-to-ALL wait without a site on a wait-only issue.

### S1.2 — Add a bounded fact to the existing queue

In `execution_analysis.cpp:513–560,1059–1096,1286–1293,1368–1425` keep
the immutable alternatives and their processed cursor. Add one independent
input per point, with three cases — unreachable, reachable finite set
(including empty), or all sites. Use static site ordinals shared by all
receivers. Start with a sorted set capped at K = 32 distinct sites as a
measurement choice. Fixed storage bounds union cost and avoids a bit vector
of function size at every point. Overflow only weakens exclusions.

Today the queue runs only when `Reaching::Join` adds a correlated fact.
Use one FIFO of (point, component) entries with separate queued bits.
A set update must never reserve an earlier position for a later correlated
delta. Preserve the D5 subsequence of correlated dequeues.

```text
seed entry with reachable empty and the existing initial alternative
on dequeue(p, component):
    clear queued[p, component] before following any edge
    if component == correlated:
        process only D5 deltas and schedule only correlated successors
        return
    out = snapshot(input[p])
    if p is a certified full wait: out = reachable empty
    else if p may issue a tracked access: out = add(out, site(p))
    for each original successor q:
        if union_into(input[q], out) changed: enqueue_once(q, summary)
```

Include every site with a queryable access in the static layout, even
when a particular visit is ambiguous. Follow both arms, zero trips,
ordinary backedges, breaks, continues and returns for the set. Propagate
even when the precise state is saturated or accelerates. Synthetic exits
from `CloseHeader` and `Recover` carry only correlated alternatives.
A reissued site becomes pending again. Never mutate the input at a fence.

For fixed K, at most K + 2 strict changes per point cover first reachability,
K additions and overflow. At most K + 2 set transfers cross each edge.
Charge bounded merges, failed joins and visits via `Charge`. Keep the
function budget and explicit work limit initially. Measure any extra
exhaustion. The whole unfinished index remains unusable.

### S1.3 — Combine answers only after convergence

Keep the set **before** each incoming issue in the final site index.
Union inputs if a site occurs at multiple points. In `Compare`
(`execution_analysis.cpp:1502–1555`) validate completeness and both access
IDs first. Apply the rule to the existing correlated verdict, including
the early whole-root and partial-window return paths.

| Evidence | Result |
| --- | --- |
| Proof disabled, site possibly pending or set overflowed | Preserve the correlated answer |
| Old site absent and correlated answer unknown | Excluded, empty windows |
| Both exclude | Excluded, empty windows |
| Absence conflicts with an exposure or synthetic candidate | Fail the invariant in tests. Return unknown with cleared windows in production |
| Incomplete index or invalid access | Unknown, empty windows |

Presence never proves exposure. A full wait does not restore first use,
generation or scalar bindings. Retain the existing receiver-specific and
inferred dependencies for the correlated analysis. Keep endpoint selection
unchanged. An unknown becoming excluded alone cannot remove an emitted edge.

### S1 acceptance

- Require all 600 post-loop fenced cases excluded. Preserve every original
  definite result and every previously observed paired window. Investigate
  every new exclusion on the unfenced sample against its trace.
- Extend `CheckSchedule`, `CheckNativeLoopFixedPoint` and `CheckBoundedWork`
  in the C++ test. Cover duplicate arrivals, K and K+1 sites, a full wait
  after overflow, reissue, invalid worker, scoped wait, delayed predecessors,
  reversed successors, optional barriers and a zero-trip bypass. Exercise
  a self-edge and a late change to the set alone after correlated saturation.
  Compare the correlated dequeue sequence and answers before filtering
  with D5 under ample budget.
- Start the invalid-worker, opaque-control and scoped-wait tests with a
  verified correlated unknown. Require it to stay unknown. Replace the
  bad wait with a certified full barrier on supported control and require
  exclusion. For opaque control the proof stays disabled even with a fence.
- Use this body order in the Python reference helper. The read at 16 reaches
  the refill at 17 before its barrier. Moving the barrier to the tail
  excludes the pair. A conditional tail with a feasible bypass exposes it.

```python
for i in pl.range(18):
    if i == 17:
        refill = pl.load(b, [0, 0], [8, 32], target_memory=pl.Mem.Vec)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    if i == 16:
        payload = pl.tile.full([8, 32], pl.FP32, 1.0)
        used = pl.tile.cast(payload, pl.FP16)
```

- Require equal charged work across the stable 64, million and billion
  trip cases. Keep the synthetic exact-budget test. In the internal native
  constructor (`execution_analysis.h:95–109`, `execution_analysis.cpp:1447–1459`)
  forward an optional work limit to `Index`, defaulting to the current
  function budget. Use the C++ partial-window case to measure W. At W
  require identical nonempty endpoints and windows. At W−1 require an
  incomplete index, unknown, no endpoints and a cleared prefilled window
  vector. Block S2 on unexpected exhaustion or changed production controls.

## S2 — Locate the first loss of precision

Keep diagnostics outside semantic equality, scheduling and work charging.
Use bounded internal counters and the existing `LOG_DEBUG` facilities,
with no release-mode per-visit trace. For a single-query reproducer record
the first observed event of each kind with point, class, count and stage.
Do not attribute an unrelated event elsewhere in a function to the query.

| Location | Distinguish |
| --- | --- |
| `execution_analysis.cpp:249–296,363–493,513–560` | Lost pending, first-use or scalar evidence versus class saturation at a header, exit or suffix |
| `CloseHeader:712–821` and `loop_partition.cpp:323–342` | Incompatible residue, guard cut or unproved cycle. Declining acceleration alone loses no evidence |
| `execution_native.cpp:432–458,483–519,634–711,807–824` | Unsupported issue, unresolved footprint or alias, truncated history and uncertain delivery |
| `Charge:1090`, `Compare:1502–1555` | Incomplete solve, unmapped endpoint, uncertain completion or first write, unsupported pipe pair and window overflow |

Run identical inputs in separate processes with `PYPTO_LOG_LEVEL=debug`
and `PYPTO_LOG_LEVEL=warn`. The logger reads the variable once. Use serial
`pytest -s` for diagnosis. Require identical answers, windows and work.
Record both the correlated verdict and S1 contribution. The reference
helper `_native_order` runs only through `init_mem_ref`. Keep that evidence
separate from Default pipeline results. Confirm a cause only by a scoped
proof or a single-change reproducer that restores the expected answer.
Otherwise label it suspected or unclassified.

- Revisit the original 107 unknowns separately from D5's 109 fenced unknowns.
  Reproduce 97 runtime and 10 literal stops. Moving the guard before the
  loop recovered 82 runtime answers in the diagnostic experiment. Use this
  only to isolate the missing information.
- Compare 17 and 18 trips with a head barrier and a cast at `i % 17 == 0`.
  Contrast with `i % 2 == 1`. Record the first saturation point and whether
  the full wait after the loop resolves the query.
- With a head barrier and cast at `i % 4 == 3` in `range(3, n, 2)`, compare
  one loop with an enclosing `range(2)`. Put the refill under `n == 25`
  after both loops. Check literal and preconstrained variants as controls.
  The final visit is 23. Expect exposure without the final fence and
  exclusion with it. Record any remaining unknown explicitly.
- Repeat the pre-lifetime static probe from D5 without the 512-pair sample
  limit. The review found 3,831 pairs, 545 missing an endpoint, 3,274
  mapped unknowns and 12 exclusions. Separate mapping, transfer and
  lifetime selection. Preserve pair identities and record skipped queries.

### S2 measurements

The 600 original answers matched D5 individually. All 600 fenced cases
were excluded, including the 109 previously unknown. Debug and warning
runs agreed on the answers, windows and work. Every measured solve
completed. The reference cases below use `init_mem_ref` and produced no
partial windows. Work and peak are maxima within each group. Peak counts
all facts retained at one point, including superseded facts. The class
height includes the saturated element at 17. The class number is
`3 * source + path`, with entry, successor and recurrent numbered 0–2.

| Input | First local saturation | Correlated answer | After S1 | Work | Peak |
| --- | --- | --- | --- | ---: | ---: |
| 97 runtime stops, original unknowns | 84 exit, 9 suffix, 4 header | 97 unknown | 97 unknown | 7953 | 22 |
| 10 literal stops, original unknowns | 10 header | 10 unknown | 10 unknown | 4924 | 19 |
| 109 D5 fenced unknowns | 86 exit, 9 suffix, 14 header | 109 unknown | 109 excluded | 8494 | 22 |
| 97 runtime stops, guard before loop | 15 header | 75 excluded, 7 exposed, 15 unknown | Same | 5973 | 19 |
| Modulo 17, 17 trips | None | Excluded | Excluded | 3343 | 18 |
| Modulo 17, 18 trips | Header | Unknown | Unknown | 3766 | 19 |
| Modulo 2, 17 trips | None | Excluded | Excluded | 792 | 6 |
| Modulo 2, 18 trips | None | Exposed | Exposed | 711 | 5 |
| `n == 25` after one loop | None | Exposed | Exposed | 966 | 7 |
| `n == 25` after two nested loops | Header | Unknown | Unknown | 13875 | 37 |
| Nested, literal stop 25 | None | Exposed | Exposed | 2164 | 12 |
| Nested, `n == 25` before loops | None | Exposed | Exposed | 2289 | 12 |

The first local saturation counts only a new class overflow. An incoming
already saturated fact carries the same height. A declined cycle leaves
ordinary transfer available. The observed locations establish where the
cap was reached. The primary cause of the 107 original unknowns remains
unclassified. Moving the guard recovered 82 answers and changed the
constraints available throughout the loop. No mergeable exit batch has
been demonstrated.

The nested runtime case declined 10 repeated projections before header
saturation. The final read at 23 and the literal and preconstrained
controls support exposure. The post-loop fence excluded every variant.
Repeated projection is a suspected cause. Test this single change first in
S3 and require the unfenced witness to establish the connection.

For 8, 16 and 32 write pairs the native test rejected 128, 512 and 2048
cross-pipe queries respectively. Charged work changed from 1173, 3365
and 10821 in D5 to 1414, 3846 and 11782 in S1. The correlated dequeue
sequence and the partial window `[256,384) × [0,1024)` were preserved.

### Default pipeline corpus

All 28 PyPTO-Lib entries lowered at `a2998c6`. The 232 function records
included 103 AIC or AIV functions. The unrestricted probe preserved all
3,831 directed pair identities from D5. The first 512 pairs per function
form a 568-pair subset. The counts below cover the full probe.

| Stage | Directed pairs |
| --- | ---: |
| At least one access missing from the layout | 545 |
| Both accesses mapped | 3286 |
| Mapped, correlated exclusion | 12 |
| Mapped, additional S1 exclusion | 155 |
| Mapped, still unknown due to uncertain completion | 3119 |
| Mapped, exposed | 0 |

Of the mapped pairs, 3,266 lacked both endpoint roles, eight lacked only
the old role and eight lacked only the incoming role. Four pairs met both
role and lifetime conditions. These were intervals 0 and 2 in both
directions in `dn_w2_act` and `sh_w2_act`. All four were already excluded
by the raw probe. The ordinary sweep recorded no comparisons for them
and produced no ordinary edges. Separation checks occur after lifetime
selection. The absence of a comparison does not establish which later
filter applied.

## S3 — Refine only the measured loop bottleneck

Choose one experiment at a time in `execution_analysis.cpp:129–159,712–821`.
Keep `loop_partition.cpp` responsible for guard boundaries. Never skip
a backedge when proof fails. Preserve frame indices and all existing facts.

| S2 finding | First experiment | Stop condition |
| --- | --- | --- |
| Exit saturation | Confirm equivalent pieces in one `CloseHeader` batch before `PushLoop`'s exit join and result binding. Only then try coalescing | Ordinary exits arriving separately are outside this experiment. Keep pieces separate if carried values, proof ancestry, guards, generation, occurrence history or any other non-stop fact differs |
| A second projection of the same periodic parameter is refused | Intersect identical residue restrictions on the same variable with the new interval, preserving period, origin and width | For unsupported combinations, decline acceleration and retain ordinary transfer |
| Header saturation before any cycle proof | Isolate the growing facts and request a separate domain design | Exit merging cannot fix an earlier loss. Keep the current cap |

For an exit merge require the exact union to fit one existing `Bound`.
Never fill holes, merge constraints independently across variables or
overwrite a published fact. Check downstream scalar evaluation and byte
materialization. Combining two singleton bounds can lose concrete indices.
Keep the original pieces when downstream precision cannot be justified.

For repeated projection, validate **every** phase before publishing any
exit. With the same parameter and period, compare residue sets modulo
the period, including wraparound. Clip identical sets to the allowed
interval and drop proven disjoint phases. Reject the entire acceleration
on partial overlap, arithmetic uncertainty or unsupported representation.
Retain the original periodic constraint on the remaining continuation.
Require the nested test to reach the repeated projection and exercise
matching, disjoint and unsupported cases, with no speculative exits.

For `range(0, n, 2)` with a head barrier and a read at `i % 4 == 0`, pin
the stop only after exit. Stops 21 and 22 must expose the read, 23 and 24
must exclude it. Reverse the stride, add a one-off wait, break and continue,
and compare with ordinary transfer on small loops. Include a carried value
and a stop-dependent byte offset. Require a recovered trace-backed result
in the selected group, no contradicted definite answer, no lost witnesses
or windows and no new budget failure. Report work and storage deltas.
Discard an experiment without demonstrated benefit.

### S3 measurements

The repeated projection experiment recovered the nested `n == 25` witness.
The second inner loop clipped the original residue interval. Two repeated
projections each matched one phase and discarded one disjoint phase.
The final read at 23 reached the refill. The post-loop fence still excluded
this pair. With a carried count of 3 and `n == 21`, the DMA row
`n + count + (-24)` resolved to zero and the last read at 20 was exposed.

| Input | S2 answer | S3 answer | Max work S2 → S3 | Max retained facts S2 → S3 |
| --- | --- | --- | ---: | ---: |
| Nested `n == 25` | Unknown | Exposed | 13875 → 6067 | 37 → 22 |
| 68 nested signed-width cases, strides ±2 and ±3 | 68 unknown | 34 exposed, 34 excluded | 13957 → 6067 | 37 → 22 |
| 68 sequential identical loops | 8 exposed, 60 unknown | 34 exposed, 34 excluded | 9733 → 4636 | 28 → 18 |

Three groups of 68 incompatible cases kept their answers. The solver
declined 612 shifted partial overlaps, 340 period mismatches and 170
width mismatches. The width cases also reached 102 disjoint prefix
phases. A later unsupported phase rejected the entire batch before
publication. The 68 nested one-off tail waits remained unknown.

The 108 nested jump cases used `i == start + 10 * step` with two outer
visits and varied the wait position around the jump or cast. The 54 break
cases gained 20 exposures and 34 exclusions. The 54 continue cases
remained unknown. A separate earlier continue at `i == 2 * step` after
the read exposed the later read, consistent with ordinary transfer.

All 600 original and 600 fenced answers were preserved, including the
107 original unknowns. The signed-width and jump results matched their
concrete traces wherever definite. The observed recovery supports keeping
the repeated projection change and the existing 16-alternative limit.

## S4 — Reassess the remaining correlations

Use the S2 table updated after S3. Keep the same feasible guard, visit,
storage generation, occurrence, pending receiver, incoming first write,
paired bytes and baseline order in every exposure witness. Change one
component only when an isolated case demonstrates a benefit.

First test the suspected arrival-order asymmetry in `ActivateContinuation`
and `Process` (`execution_analysis.cpp:1300–1399`). Adapt the C++ delayed
preheader case at `dsa_execution_test.cpp:553–576`. Start with no pending
work. Delay the `p` arm of an independent Boolean branch, then put
`if n % 2 == 0: ALL` immediately before the finite nonlinear loop.
The early binding activates recovery before the other reaches the diamond.
Swap the delay and compare the same binding. Verify equivalent arriving
facts and count both replay and late recovery routes. Delaying only one
arm of the diamond cannot exercise both routes for the same marker.
Compare normalized contributions, completion, all layout access IDs,
orders and paired windows. If the routes produce different contributions,
normalize joined guards through one helper before both recovery paths.
Repeat near saturation and with an early exit.

Test mutually exclusive arms, reissued producers, scoped waits and paired
partial writes in `test_dsa_reuse_dataflow_reference.py` and
`test_dsa_execution.py`. Never manufacture a witness by joining a reader
on one arm with an overwrite on the other. Keep selective completion
summaries or new operation coverage for separate evidence-backed work.

**Final gate.** Update both language versions of the recognition principles
with measured outcomes and remaining limits. Preserve the 18 controls built
from production `a4bbcf94` against the D5 baseline, including exact windows.
Lower all 28 PyPTO-Lib entries at `a2998c6` under the Default strategy.
Compare the same 232 function records, ordered endpoint pairs and costs
before placement. Explain any edge change using a feasible trace.
Report the static probe separately. Zero edges alone cannot validate recall.

### S4 measurements

The native test swapped the delayed `p` arm before the unresolved diamond,
reversed successor order and varied trip count (18, 19, 1,000,000) and a
break at 18. Across 24 solves each route received 12 joined markers for
each binding. The incoming facts agreed. In S3 replay published an extra
ambiguous contribution per solve. Late arrival discarded that marker.
Both paths now call `State::NormalizeJoinedGuard` on a copy before recovery.
S4 removed the 24 ambiguous publications and retained all 48 precise
contributions. Completion, layout IDs, endpoint roles, correlated and
filtered orders and sorted byte windows agreed. The internal difference
had no observed effect on the external answers.

The 144 independent delay swaps retained 48 exposures, 48 opposite-arm
exclusions and 48 fenced exclusions. Reissuing a read after the wait
exposed the later read. A direct V-to-MTE2 flag excluded the pair.
After recovery the same scoped flag left uncertain completion and an
unknown result. A full wait then excluded the pair. A flag to MTE3
alone left the MTE2 refill exposed.

The Default pipeline exposed the paired store and fill without a break
under both delay orders, charging one unit for `[128,192) × [0,32)`.
With the break, the raw query returned unknown with uncertain completion.
Neither endpoint was selected and no ordinary penalty was emitted.
The native counted-loop test retained its exact `[256,384) × [0,1024)`
window with and without a break.

All 13 native tests and 28 focused S4 cases passed. S4 matched S3
individually on the 600 original and 600 fenced cases, 476 signed-width
cases and 216 jump cases. The 18 production controls retained their
ordered pairs, costs and exact windows. The Default pipeline retained all
232 function records from the 28 entries and emitted no ordinary edges.

The separate static comparison matched S2 across all records, including
skipped access reasons, ordered pairs and edges. Of 103 in-core functions,
46 had static accesses and six had comparable pairs. All 305 debug solves
completed, including the analyses for the probe and recognizer.

## Reproducible corpus comparison

The opt-in helper `tests/ut/ir/transforms/dsa_execution_probe.py` takes
the external checkout and a JSON output path. Ordinary unit tests need
no external checkout. Capture the debug log separately from the result.

```bash
PYPTO_LOG_LEVEL=debug python tests/ut/ir/transforms/dsa_execution_probe.py \
  "$PYPTO_LIB_CHECKOUT" build/corpus.json > build/corpus.log 2>&1
```

Import these modules under `models.` at PyPTO-Lib `a2998c6`. Call
`.lower()` for each listed entry under a `PassContext` with DSA-RP and
Buffer IR disabled. Use a before-pass callback at `AllocateMemoryAddr`.
Record a failed lowering or missing callback as a failed entry.

```text
glm5_3_flash.vision vision_attention_test vision_mlp_test vision_patch_embed_test vision_fusion_test
glm5_3_flash.kda kda_conv_prefill_test kda_conv_decode_test kda_projection_test kda_output_test decode_kda_test
glm5_3_flash.elementwise elementwise_test
qwen3_8_27b.chunk_cumsum gdn_chunk_cumsum_test
qwen3_8_27b.chunk_h gdn_chunk_h_final_test
qwen3_8_27b.scaled_dot_kkt gdn_scaled_dot_kkt_test
qwen3_8_27b.solve_tril gdn_solve_tril_test
deepseek_v4_flash_lowlat.hc_post hc_post_test
qwen3_8_27b.swiglu_quant qwen3_swiglu_quant_test
deepseek_v4_flash_lowlat.hc_head hc_head_test
deepseek_v4_flash_lowlat.hc_pre hc_pre_test
qwen3_8_27b.act_quant qwen3_act_quant_test
qwen3_8_27b.gated_rmsnorm gdn_gated_rmsnorm_test gdn_gated_rmsnorm_bf16_test
qwen3_8_27b.attn_gate_quant qwen3_attn_gate_quant_test
glm5_3_flash.mhc mhc_head_test mhc_post_test mhc_mixes_test
glm5_3_flash.rmsnorm rmsnorm_quant_test
glm5_3_flash.dense_mlp dense_mlp_test
glm5_3_flash.expert_shared expert_shared_test
```

In the callback join `_collect_dsa_operation_sites` to
`_collect_dsa_physical_accesses` by site, operand index and result flag.
Use slot position for `_compare_dsa_execution`. For in-core functions keep
nonempty static byte runs, resolved bases, known spaces and pipes, and
directions other than never. In collection order pair every old access
with every write in the same space on a distinct base and pipe. Keep both
directions when valid. Save the first 512 per function for the D5 comparison
and all pairs for S2. This enumeration belongs only to the offline probe.

Key rows by module, entry, function, site, slot and direction at both ends.
Use IR identity for base comparison within a run and stable ordinals in
output. Record skipped inputs and causes. Separate missing `Layout` accesses
at `AccessFor` from mapped accesses omitted by `Endpoints()` and from
lifetime filtering. Use bounded debug records for internal classifications.
Compare orders separately from `recognize_dsa_reuse_penalties` results.
Do not infer a reason from a missing penalty.

## Precision revisions after S4

**Reviewed design.** These five steps replace the P0–P5 proposal.
S4 is the measured baseline (the local changes on `c991ad1d`). The
sections above record its history. No step below describes a shipped change.
Keep one forward worklist for arbitrary nesting, the structural summary,
the recurrence checks and the converged execution index. Preserve the
operation and footprint contracts, allocator, weights, lifetime rules,
emitted synchronization and public interfaces. Keep the existing per-class
and function limits. Runtime trip counts never determine eligibility.

The [recognition principles](dsa-rp-recognition-principles.md) cover
the MLIR, AIR, TileLang-Ascend and Triton precedents. Two Clang examples
inform the scalar design. [Flow conditions](https://github.com/llvm/llvm-project/blob/72c2ab43551790ab482d86bdb1440aed0a6ce886/clang/lib/Analysis/FlowSensitive/DataflowEnvironment.cpp#L487-L509)
keep values associated with the paths that produced them.
[RangeSet point removal](https://github.com/llvm/llvm-project/blob/72c2ab43551790ab482d86bdb1440aed0a6ce886/clang/lib/StaticAnalyzer/Core/RangeConstraintManager.cpp#L869-L882)
keeps a scalar exclusion local to a value. Here those ideas must preserve
visit identity and periodic bounds within a fixed budget.

### Step 1 — Define what the index can prove

For one ordered pair of access IDs in a supported function, ask whether
overlapping the two placements would introduce ordering on some feasible
execution. Keep execution order separate from later lifetime admission,
the placement geometry and the solver cost.

- **Possible pending sites.** At each point union predecessor sets over
  all structural edges, including zero trips and backedges. Only a
  certified full wait clears the outgoing set. A complete covering
  analysis can exclude a missing old site. Membership leaves
  the query unresolved. Structural paths may be infeasible. Missing
  coverage disables this proof.
- **Correlated alternatives.** One alternative ties a feasible input
  domain and loop frame to storage generations, outstanding reads and
  writes, producer occurrences, waits delivered to each receiver and
  first-use evidence. Unresolved guards and uncertain facts cannot
  certify the affected observation. The same issue can recur on
  different visits. Compare occurrences within one history.
- **Exposed** requires a nonempty feasible execution with the old access
  still pending on the incoming pipe and a compatible first overwrite.
  Keep both byte ranges from that execution together. Endpoint masks
  select candidates only. A complete correlated proof can also exclude
  when it rules out every feasible alternative, including any unknown
  remainder. A supported static impossibility such as the same pipe
  can independently exclude.
- **Unknown** covers incomplete solves, unmapped queries, insufficient
  evidence and conflicting proofs. Clear windows on all non-exposures.
  A conflict must also fail the invariant tests. An exposed result with
  no windows means a proven whole-root pair. Synthetic `Candidate` is
  insufficient for a production penalty.

In `execution_analysis.cpp` check `Reaching::Join`, `Site::Observe` and
`ExecutionAnalysis::Compare` separately. Publish only after convergence.
Unreachable, unknown and proved empty have different meanings. Where an
effect loses information, later proof requires independent evidence.

**Example and acceptance.** Use these statements in an AIV function with
FP32 tensor inputs `a` and `b` of shape `[8,32]`. ALL below abbreviates
`pl.system.barrier(pipe=pl.PipeType.ALL)`.

```python
payload = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
used = pl.tile.cast(payload,pl.FP16)
refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)
```

Expect cast read → refill exposed and one whole-root penalty of cost 1.
Insert ALL between cast and refill for exclusion. Repeat with
`payload = pl.tile.full([8,32],pl.FP32,1.0)` and inspect the cast itself.
A write hazard from the fill could otherwise mask a missed read hazard.
Keep the row-2 store from a [4,16] FP32 tile followed by a [1,8] fill
as a partial control, requiring exactly `[128,192) × [0,32)`.

Use `tests/ut/ir/transforms/test_dsa_execution.py` and its `_edge`
callback at `AllocateMemoryAddr` with Ascend910, Default, DSA-RP and
Buffer IR disabled. Locate operations by identity and role, use slot
positions for `_compare_dsa_execution`, and record raw order separately
from normalized costs and windows. In `test_dsa_reuse_dataflow_reference.py`
compare both this pipeline and `_native_order` after `init_mem_ref` against
independent concrete traces from `_execute` and `_witnesses` or exhaustive
enumeration. Both compiler paths share code. Agreement alone is insufficient.
In `tests/ut/cpp/dsa_execution_test.cpp` distinguish the correlated verdict,
summary availability, proven absence and final verdict using internal
observations. Check identities, charged work and windows independently.

### Step 2 — Separate continuation, completion and first use

At S4, `Advance` can activate a continuation when a loop exit becomes
ambiguous. `Recover` restores the preheader's `opaque_first` after
`Opaque()` and resets native history. A missing history looks empty to
`SameHistory` in `execution_native.cpp`. Losing information can thus
enable a lexical first-write proof. Audit both this existing path and
ordinary transfer. Apply the same proof at both, without adding a second
fallback alternative to every successful ordinary exit.

| Question | Required evidence | What it permits |
| --- | --- | --- |
| Can control reach the continuation? | Feasible preheader plus the independent `LoopPartitions::HasContinuation` proof, including schedule, step, exits and DMA validity | Continue with the surviving bindings. Discard unknown loop results. |
| Has a producer completed for this receiver? | A matching occurrence and delivery or a certified covering wait | Retire just the covered obligations. |
| Is the incoming write fresh? | Exact first-use evidence for this generation and byte range, or the independent lexical proof below | Consider these bytes for a first overwrite. |

1. Extend the bottom-up pass in `loop_partition.cpp` with conservative
   flags for unbounded storage, ordering and global-memory (GM) effects.
   Include nested regions and abrupt exits. Use the existing exact
   zero-trip edge when the body is impossible. Do not recover a second
   arrival for that entry. For a possible body include every skipped
   effect. Missing continuation evidence disables recovery.
2. In `Worklist::Prepare` build one earliest-possible-touch index over
   canonical physical bases. Include missing native transfers using
   `OperationEffects` and `FootprintAnalysis::Describe`, covering views,
   tied results, operands, workspaces, carries and conditional slots.
   Count unknown bytes on a known base as a possible whole-root touch.
   Include simultaneous reads first. This index grants no query endpoints.
   Use bounded region flags and one global index, avoiding copies of
   descendant root sets at every ancestor.
3. In `Transfer`, `Recover` and `FirstWrite` allow an extra lexical
   proof only for a represented acyclic new root with no earlier possible
   touch, simultaneous read, carried alias or multiple writers. An omitted
   local data operation must have complete bounded effects and no hidden
   ordering. Unresolved aliases, unknown workspaces, unbounded effects,
   unsupported workers or opaque control block that shortcut. Keep global
   loss sticky. Require a certified covering wait before using the extra
   proof across an omitted native transfer. A wait alone never proves
   freshness. Preserve precise ordinary evidence on unaffected paths.
4. Preserve uncertainty from both preheader and skipped body for writers,
   GM stores, deliveries and event tokens. Distinguish lost from empty
   history in `NativeHistory`, `Dma`, `OrderingIssue`, `NativeBuilder::Find`,
   `DataIssue`, `ScalarInputs`, `NormalizeHistory` and history equality.
   Root-region ALL (`path.id == 0`) can settle outstanding completion and
   covered GM dependencies. It cannot reconstruct missing writer provenance,
   event tokens or earlier touches. Only an event-specific proof can
   settle a lost token. Include new facts in equality, recurrence,
   widening, work charges and observation. No new opcode exceptions.

**Checks.** Before the step 1 suffix, load a separate tile, apply
`pl.tile.abs`, then ALL. S4 exposed this case and returned unknown for
`neg`, `exp` and `sqrt`. Require exposure for each independently certified
prefix, including one whose result is still live. Cross with an earlier
view read of the incoming base, an unknown effect before a known one,
bypassed waits and a GM store before or inside the loop followed by
overlapping or disjoint reloads. Require a separate proof for every
definite answer. A possible hidden touch must block the shortcut.

For this AIV prefix, vary the Boolean guard, the trip count and the wait.
Append the step 1 suffix after the final ALL.

```python
if p:
    pl.system.barrier(pipe=pl.PipeType.ALL)
for i in pl.range(10):
    pl.system.syncall()
    if i*i == 4:
        pl.system.barrier(pipe=pl.PipeType.ALL)
pl.system.barrier(pipe=pl.PipeType.ALL)
```

S4 reported exposed at 10 trips with the prefix guard and unknown
without it. Both were unknown at 9. Without the guard, 17 → 18 trips
also changed unknown to exposed. These observations motivate checking
the proof source. They do not establish that the exposure is wrong.
Require the same independent suffix proof wherever its premises hold.
Saturation alone can never justify an exposure. Repeat with a nested
loop, break before a wait and a zero-trip bypass. Pair a preheader signal
and post-loop wait, then move the signal into the skipped body.

### Step 3 — Project dead Boolean inputs safely

Five independent Boolean guards can retain 32 valuations even after
their last uses. Four separate `if pi: ALL` statements followed by ALL
and the step 1 suffix exposed on S4. Adding a fifth produced unknown.
Aim to coalesce equivalent histories before saturation.

**Projection rule.** In `Worklist::Propagate`, apply projection only to
a local incoming copy after edge evaluation, before `Reaching::Join`.
Limit removal to immutable Boolean function inputs in `State::values`.
Never project while `state.guard` exists, including joined markers and
choices bound inside either arm. A post-`Choices` identity at the split
cannot account for later choices.

```text
unresolved or joined guard   retain every binding
complementary normal exits   compare unprojected facts and frame evidence
discharged precise copy      project on its next eligible outgoing edge
unmatched arm                preserve stored marker, local copy stays uncertain
```

Pair only opposite truths for the same branch and original entering
alternative, with matching complete semantic facts and identical loop
frame evidence (`Frame::SameEvidence`). The restrictions must remain exact. Invalidate the affected
proof on destructive uncertainty. Nested unresolved conditions and
abrupt exits keep the conservative ambiguity fallback. Preserve
`NormalizeJoinedGuard` on local copies in `Process` and `Recover`.
Never mutate predecessors, recurrence evidence or stored alternatives.

**Last use.** In `Prepare` compute strongly connected components (SCCs)
iteratively. Number the condensation graph topologically, breaking ties
by minimum point ordinal. Record maximum use rank and propagate through
shared scalar definitions in dependency order. Include edge bindings at
their source, loop bounds, yields, carries, predicates, submissions,
conditional effects, DMA offsets, descriptors, shapes, views and attributes.
Retain inputs for incomplete coverage or for any outstanding observation
or proof that still needs them. Project only if the target rank strictly
exceeds the last use rank. Apply the rule also to accelerated and recovered
arrivals only when structural reachability is proved. Charge preprocessing
and projections. Avoid a point-by-variable matrix.

**Counterexample.** Insert this between cast and refill using five
Boolean inputs. At the outer split S4 declines to enumerate 32 choices.
The inner guards can bind inputs later.

```python
if p or (q and r and s and t):
    if p or q:
        pl.system.barrier(pipe=pl.PipeType.ALL)
else:
    if not p:
        pl.system.barrier(pipe=pl.PipeType.ALL)
```

All 32 valuations wait. A bypass in the first arm requires both `p`
and `q` false. A bypass in the other requires `p` true. Neither can
reach that arm. S4 returned unknown. Dropping these bindings before
pairing could invent exposure. Require no exposure even with delayed
and reversed arrivals. Remove `and t` for the four-input exclusion.
Invert both inner tests for a real bypass, exposed for four inputs.
Also check the outer condition `p or n % 2 == 3` with inner tests
`p` and `not p`. It reduces to `p` and must never expose. Delay the arm
that alone introduces an input. Vary guard order and branch nesting.

**Gate.** Recover the five dead guards without losing the four-guard
result. A read under `p` and refill under `not p` on the same visit
must stay excluded. Keep a live input through a derived expression,
next iteration, carried value, conditional slot and address calculation.
Check projection idempotence and identical normalized answers under
successor permutations. Recheck step 2 after projection changes
saturation. Measure long chains.

### Step 4 — Represent scalar restrictions without duplicating histories

**Experiment first.** Replace the proposed equality split and literal-count
screen with exact point removal inside each `Bound`. Evaluate this through
all control flow, including nested loops. A later unrelated loop must not
disable refinement. Keep the existing alternative cap. Production adoption
requires step 5. Treat exact reunification as a separate experiment.

```text
domain(n) = [lo, hi] ∩ {v | Phase(v) < width} minus excluded literals
before    n != 0 inside [-4,4] → unresolved guard
proposed  n == 0 → {0}         n != 0 → [-4,4] minus {0}
```

- In `Restrict` and `Refine`, initially support direct immutable INDEX
  inputs compared with checked constants, either operand order. Compute
  both restrictions from the original domain. Swap for inequality.
  Verify disjointness and exact coverage. Distinguish an empty set
  (infeasible) from failure to represent the result (unresolved).
- Keep a small fixed-capacity sorted unique list per bound. Select its
  capacity from work, memory and coverage measurements, independently
  of particular literals or trip counts. Normalize after each operation.
  Drop irrelevant exclusions. Advance endpoints to admissible residues
  past excluded values using checked arithmetic, without scanning the
  interval. Recompute emptiness and singleton status. Carry the three
  outcomes through ordinary and accelerated refinement. Replace the
  `Clip(...).value_or(false)` shortcut in `Bound::Intersect` where clipping
  can fail. On failed point removal restart both arms from the original
  domain with conservative S4-style refinement, retaining prior exclusions
  and any independently provable singleton. Leave an unrepresentable
  arm unresolved. Never infer infeasibility from overflow. Test exactly
  at capacity and one past it, including a singleton on the other arm.
- Carry the same domain through evaluation, DMA validity, conditional
  effects, observation, equality, clipping and loop exit projection.
  `CloseHeader` must establish restriction by subset along the actual
  predecessor chain, including exclusions and residue bands, before
  substituting bounds. Verify each projected phase. Decline acceleration
  atomically on uncertainty and keep the ordinary backedge.
- **Optional exact reunification.** Only at the owning structured join,
  require two fully accounted normal arms of one split, no unresolved
  guards, no missing or abrupt exits, identical memory, completion and
  frame evidence, and equal other scalar facts. Verify that the exact
  union recovers the original input domain. For example, a redundant
  conditional wait on an already empty history may admit one common
  successor. A wait on only one arm with an outstanding reader cannot.
  Decide before downstream publication, with a bounded deterministic
  protocol for late, infeasible or missing arms. Prove neither arm has
  an outstanding predecessor or backedge contribution. Prove progress
  and charge buffering. Without this proof keep separate alternatives. Never retract a
  propagated state or overwrite a recurrence backlink.

**Correlation control.** With independent inputs `m` and `n`, wait on
matching signs and guard the refill by one chosen quadrant. The two
no-wait quadrants share a pending history. Independently unioning the
two scalar domains would invent a no-wait execution on the diagonal.

```python
if m < 0:
    if n < 0:
        pl.system.barrier(pipe=pl.PipeType.ALL)
else:
    if n >= 0:
        pl.system.barrier(pipe=pl.PipeType.ALL)
if m < 0:
    if n < 0:
        refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)
```

Use the first two statements of step 1 before this fragment. Vary the
refill quadrant and invert which quadrants wait. S4 matched all eight
ordered cases. Replacing `<` and `>=` throughout with `==` and `!=`
gave six unknowns and two correct definite answers. Require the exact
four exclusions and four exposures in each family.

**Capacity and recurrence controls.** Exact holes avoid cloning a state
per gap. They can still keep more histories precise on a backedge.
The following are S4 controls and predicted risks, not measurements
of the proposed representation.

| Family | Required comparison |
| --- | --- |
| `if n == 0: ALL` before the suffix guarded by `n == 1` | Recover exposure, as S4 does for the `n <= 0` prefix. Exclude incompatible read and write guards. |
| Separate `if n == 2*k: ALL` guards, then ALL and suffix | Preserve S4 exposures at 7, 8 and 9 literals (peak class 8, 9 and 10). Repeat with duplicates and reversed operands. |
| Four even literals with live `p` tested before and after | S4 exposed at peak 10. Equivalent nested ordered comparisons saturated at 17. Repeat with `m < 0` and with 14 ordered cuts on `n` before `n == 30`. |
| `if n == 0: ALL`, then `range(13)` with ALL and suffix inside `if i*i == 100`, then `if n < 0: ALL` after the loop | S4 exposed at peak 13. Replacing the first guard with `n <= 0` reached 17 and lost exposure. Require the original exposure to survive. |
| Stride 3 exit with all but one feasible stop excluded | Check singleton, then remove the last value. Repeat with negative stride, nested loops, integer extrema and unaccelerated traces. |

A literal count alone misses other live dimensions. If verified answers
regress, hold the experiment and evaluate reunification separately.
Do not raise the cap or introduce a loop-specific exception.

### Step 5 — Measure saturation before adding another analysis

Retain S4 class saturation. The seventeenth distinct alternative
supersedes the class. In `Solve` observe only converged, non-superseded
facts. One complete compatible observation in another class can still
establish exposure if both endpoints remain eligible and the query is
representable. Independent full-wait exclusions survive local loss.
Function work exhaustion invalidates the entire index, including endpoints
and windows. Do not retain provisional witnesses by arrival order.

**Measure after each change.** Compare S4, steps 2 and 3, then bounded
exclusions alone and with exact reunification if implemented. Pin the
source snapshot, input versions and seeds. Save inputs, oracle traces
and per-case outputs in the build tree. Reconstruct missing generators
in existing reference tests before relying on counts. Keep an unseen
set of combinations for independent review. Vary guard order, aliases,
pipeline direction, waits, partial bytes, nested visits, signed strides,
zero trips and abrupt exits independently. Test across the cap with one
valid witness among many histories, arriving first and last.

1. For each query record completeness, layout IDs, old and incoming roles,
   proof source, raw order, normalized pair, cost and sorted paired windows.
   Record the first local saturation by point and class separately from
   inherited loss, skipped endpoints, work exhaustion and window overflow.
   Measure peak retained facts, scratch bytes, charged work, attempted
   comparisons and compile time. Distinguish fewer unknowns from changes
   to eligibility, lifetime selection or physical coverage.
2. Repeat 600 original and 600 fenced traces by case ID, 476 signed-width,
   216 jump and 144 arrival-order cases. Run short unaccelerated controls.
   Require equal charged work for the stable 64, million and billion-trip
   examples. With adequate budget require matching answers for reversed
   and delayed arrivals on the same graph. Separately test the production
   schedule at the measured completion cost and one unit below, including
   prefilled output windows. Compare debug and warning runs.
3. At `reuse_penalty_recognizer.cpp` and `AddWindow` check permutation
   invariance at both query and normalized-pair level, including swapped
   orientations. Seventeen incomparable windows `[2i,2i+1) × [0,1)`
   for i from 0 to 16 plus `[0,3) × [0,1)` leave sixteen maximal pairs.
   Compare the covering pair first and last. Sticky overflow can hide a
   later subsumption. Require the same sixteen maximal pairs in both
   permutations. Two unknowns fail this control. Check S4 first and
   isolate any baseline defect for a separate bounded aggregation
   design before accepting affected changes. Also test true overflow,
   whole-root subsumption and distinct visits whose bytes must stay paired.
4. Repeat the 18 production controls at `a4bbcf94` and the 28-entry Default
   probe above. Account for all 232 function records and 3,831 raw ordered
   pairs (545 unmapped, 3,119 mapped unknowns and 167 exclusions at S4).
   Report per function. One contributed 3,775 pairs. The corpus emitted
   zero ordinary edges, so retain positive controls.

**Residual loop cases.** S4 had 107 unknowns among the original traces,
including 12 missed exposures. First local saturation occurred at 84
exits, 14 headers and 9 later points. Remeasure those cases individually.
Keep the following case 552 as a diagnostic, with the original IR intact.

The example uses `x: pl.Tensor[[8,32],pl.FP32]`. At `n == 21` the last
read is at 19. The wait at 39 cannot execute on that path.

```python
for i in pl.range(5,n,2):
    pl.system.barrier(pipe=pl.PipeType.ALL)
    if i % 5 == 4:
        prior = pl.tile.full([8,32],pl.FP32,1.0)
        used = pl.tile.cast(prior,pl.FP16)
    if i == 39:
        pl.system.barrier(pipe=pl.PipeType.ALL)
if n == 21:
    incoming = pl.load(x,[0,0],[8,32],target_memory=pl.Mem.Vec)
```

Pair with case 305 using `range(4,n,-3)`, `i % 7 == 2`, a wait at
−47 and a refill at `n == -28`. The last read is at −26. S4 returned
unknown for both. Removing the late wait or pinning the bound before
entry exposed both. A wait at the last read must never expose. A
covering post-loop ALL must exclude. Add an unrelated equality after
the refill and vary nesting. A function-wide unique-literal selector
would skip useful cases. Keep these controls independent of any selector.

**Decision.** Every new exposure needs one concrete trace or a verified
symbolic witness. Every exclusion needs exhaustive coverage or a proof.
Require preservation of independently verified definite answers and their
verified placement coverage on the differential suite. A newly proved
covering window or whole-root witness may subsume earlier windows.
Explain each such change and investigate every loss. Withdraw
an unsupported baseline proof only after explicit adjudication with
evidence. Reject wrong definite results, unexplained regressions,
order dependence or resource violations. Keep the affected experiment
disabled on failure. This gate makes no universal promise to preserve
every possible witness under bounded storage.

Keep preprocessing within O(N log N). Bound execution-analysis storage
and charged solve work linearly in IR and graph records. Bound each
comparison independently of function size. Retain the O(N log N + E)
lifetime sweep with E attempted pairs including rejects. Account for
up to O(E) candidate and output pairs separately. No per-pair graph
walks. Open a separate design review for positive evidence only if
measured losses of valid hazards justify the cost. Defer restricted
replay. Any future refinement must
preserve baseline exclusions, overflow decisions and existing interval
pairs, supply both endpoints and all paired facts from one feasible run,
and publish only complete results within the remaining budget.

## Verification from the active worktree

Run the focused checks after each implementation change. Repeat the
broader checks in step 5.
Use a fresh baseline if the input versions or pipeline change.

```bash
source .claude/skills/testing/load-env.sh
export PYTHONPATH="$PWD/python:$PYTHONPATH"
cmake --build build --parallel "$PYPTO_BUILD_JOBS"
ctest --test-dir build -R dsa_execution --output-on-failure --parallel "$PYPTO_TEST_JOBS"
python -m pytest -n "$PYPTO_TEST_JOBS" tests/ut/ir/transforms/test_dsa_{execution,operation_effects,reuse_dataflow_reference}.py
PYPTO_DSA_WORK_REPORT=1 ctest --test-dir build -V --parallel "$PYPTO_TEST_JOBS"
python -m pytest -n "$PYPTO_TEST_JOBS" tests/ut/ir/transforms/test_{dsa_*,memory_reuse,allocate_memory_addr_pass,declared_memref,init_memref}.py
```
