# Local AutoSync revision plan

**Current baseline:** `394204741`. The [implementation plan and acceptance tests](55-local-autosync-implementation-plan.md) govern the next five changes. Earlier sequences below record the reasoning and delivered increments. The [architecture](53-local-autosync-architecture.md) defines the endpoint-local synchronization contract.

| Order | General compiler change | Gate for advancing |
| --- | --- | --- |
| 1 | Summarize known, root-bounded and unknown-reach GM writes through views, mixed Groups and SPMD calls. Inventory manual operations and preserve tracking opt-outs on both sides. | Exercise reordered and aliased arguments, hidden effects, manual scopes and repeated visits. Replay frozen Qwen under both alias contracts and record the first unresolved effect. |
| 2 | Establish stability between submission occurrences from existing dependencies, allocation origins and the selected target's scalar-cache visibility guarantees. | Trace prefill's block table versus K-cache. Mutating a required edge, reaching task ID or visibility guarantee must invalidate the corresponding proof. Audit both models at their original ABI. |
| 3 | Share physical byte, visit and completion facts across parent and child regions. Require evidence for the local guarantee of every authored operation. | Replace the single-slot reader discovery template and migrate a mixed endpoint. Independently verify crossing demands and event consumption on loops with multiple slots, readers and skipped visits. |
| 4 | Attribute outstanding same-pipe barriers to physical accesses, native protection or event reuse before changing demand. | Compare required and emitted relations at fixed payloads. Include overlapping Vec accesses, accumulator reinitialization, small accumulators and an intervening FIX read. |
| 5 | Prepare loop phases from already-bound commands in regular and finite-Vec paths. Charge loop expansion against per-loop and remaining leaf budgets. | Verify executed command tapes on original visits, then compare dynamic guard work, compile time, native text and paired device latency. Evaluate a serializing boundary drain separately. |

The frozen may-alias baseline owns 26/32 prefill leaves (25 exact routes) and 32/34 decode leaves (32 exact routes). Count ownership by both leaf and compilation unit, and qualify exactness at crossings. Programmer-authored cross-core communication and distributed task dependencies retain their original semantics. A common serialized physical resource plan remains a later milestone.

**Gates 1 and 2 accepted.** The compiler now composes declaration-relative writes through views, Group endpoints and SPMD wrappers. The original may-alias Qwen builds retain 26/32 prefill and 32/34 decode ownership with identical native C++ across all units. The controlled disjoint build reaches 34/34 decode and 30/32 prefill. The remaining partial-plan pair needs an occurrence-specific proof for a shared work-order tensor. Gate 2 now checks those occurrences against the authored task graph and the target's cache-visibility contract. Its acceptance run retained these ownership counts and matched every Gate 1 native C++ unit. [Occurrence proof and model evidence](55-local-autosync-implementation-plan.md#gate-2-acceptance-result) [Acceptance results](55-local-autosync-implementation-plan.md#gate-1-acceptance-result)

**Gate 3 accepted.** The ordinary repeated-reader path and mixed-endpoint release path now share a region byte query. On the held-out two-slot nest, aliasing a partial overwrite changes which handoff the compiler can use. The Gate 2 Qwen units retain their compiled code and ownership. [Region composition and acceptance evidence](55-local-autosync-implementation-plan.md#gate-3-implementation-and-verification)

**Gate 4 accepted.** Individual barrier removals exposed physical conflicts at all 41 audited prefill M/V barrier sites. The shared Vec row-insert footprint removes a separate false dependency on untouched bytes. Qwen ownership, selected routes and native C++ match Gate 3 under both GM policies. [Barrier attribution and acceptance results](55-local-autosync-implementation-plan.md#gate-4-implementation-and-verification)

## Earlier implementation sequence at `57c973de6`

**Scope.** AutoSync owns instruction ordering among the pipes of one AIC or one AIV endpoint. For example, an authored FIFO pop can overwrite a local receive slot. AutoSync must finish the previous local reader before that overwrite. The programmer owns the matching remote push, the communication protocol and progress. An authored operation can supply a local completion fact only when its selected implementation guarantees it. A mixed PTOAS compilation unit needs one downstream insertion setting, so both endpoint plans must qualify before disabling insertion. This decision certifies local plans. A HOST or CHIP wrapper can supply facts about local kernel arguments. Task dependencies, collective ordering and distributed synchronization belong to their respective programming and runtime contracts.

Each row is a separately reviewable change. Start with the two red gates and frozen frontend fixtures. Accept compiler changes against original placed payloads, native operation contracts and event consumption. Record the first failed obligation when a proof declines.

| Order | Implementation | Acceptance |
| --- | --- | --- |
| 1. Repair the regression gates | Give the invocation-facts attribute one canonical declaration. Round-trip integer step parameters and a Buffer function with a docstring. Reconcile each of the six TileLang failures against its actual entry point and caller assumptions before changing an expectation. | Attribute parity and the full TileLang module pass. Printed and reparsed staged IR retain the Buffer stage, parameter facts and lowering behavior. Keep standalone unknown-caller and aliased-caller controls. |
| 2. Scope caller facts to their evidence | Make tuple provenance follow reaching definitions and joins. On multiply defined non-SSA input, reject the input or withhold the proof. In strict ownership mode recognize supported HOST wrappers and inventory every emitted endpoint and helper. Track fresh allocations, forwarded actuals and explicit disjointness contracts separately. Propagate each fact only as far as its provenance permits. Give cached scalar-read qualification an explicit scope and lifetime. If it needs stability across a dispatch boundary, require an existing guarantee or decline that read optimization. | Exercise aliased/fresh tuple arms, valid SSA joins, conflicting callers, HOST → CHIP → leaf, and an unsupported forwarding operation beside a provably fresh actual. Check default and strict entry points. Compare ordered and unordered manual submissions sharing a table. Verify what the compiler certifies and preserve authored dependencies in both. |
| 3. Certify the local plan actually emitted | Replace prefix pointer identity in the peer envelope with a check of authored cuts, operands and order that tolerates proven pure rewrites. Keep finite-Vec exactness conditional on equality of mandatory and possible completion orders. Validate endpoint pipe legality, reserved events, native setup prerequisites and physical pipe masks at their contract boundaries. Pass proven parameter bounds into fixed-schedule folding. After the final recolor/fold, verify the resulting encoding against the certified schedule and derive reported site counts from the final body. | An equivalent rebuilt prefix passes. A moved cut, lost prerequisite, misplaced WAIT or premature ID reuse fails. Include an enclosure that proves exact order and one that cannot. Check zero-trip, skipped-arm and caller-bounded cases. A failed optional encoding retains the previously verified plan. This is a targeted final-encoding check. |
| 4. Replace the positional nested-reader recognizer | Move the byte-boundary queries into production for ordinary and mixed endpoint planning. Compose the first conflicting issue, outstanding readers/writers and guaranteed completions across sequences, branches and loops. Keep guarded exact alternatives where proved. Widen the uncertain crossing when a safe enclosure exists. Carry event-consumption obligations separately into allocation. Remove the migrated two/three-statement shape restriction. | Replay first entry, backedge, skipped visits, zero trips and epilogue overwrite. Insert an independent fourth statement, add a second reader, then make that reader conditional or disjoint. Demand follows the accesses in each variant. Run the same body standalone and inside an authored endpoint, including a held-out non-Qwen nest. Deleting a required wait must fail replay. |
| 5. Compare guard encodings at fixed order | Start with the M2 exact finite-Vec and conservative plans for prefill partial merge. Freeze placement, payload order, caller assumptions and visits. Compare actual producer completions at every consumer before comparing cost. For equal-order encodings, fold equivalent arms after binding IDs and use proven bounds, including signed floor division by a positive divisor. Reuse the guard encoder in the affected emitters. | Record differences in completion order in both directions, event matches and reuse, executed predicates/divisions/flags/barriers, static payload growth and compile time. Use LM head and persistent GEMM as controls and two-trip residual RMS as the code-growth case. Benchmark distinct native objects with same-object controls before making a latency-based choice. An exact result stays available whenever its order is realizable. |
| 6. Remove excess ordering with an access witness | For each suspect barrier or handoff, identify the concrete producer and first consumer it orders, their placed bytes, the native prerequisite and any event-reuse obligation. Fix the earliest contract or planner decision that introduced an unjustified relation. Start with the LM-head matrix barrier and the TileLang dual GEMM and Qwen FIX cases as investigations. | Keep the LM-head zero-row transition into an initializing matmul. Pair a qualified native accumulator chain with a small unprotected accumulator, and disjoint load slots with overlapping ones. Remove a command only after checking original byte hazards and consumption before republication on all admitted paths. Record any gained overlap as completion-to-issue pairs. |

After the migration, rerun the pinned unchanged Qwen prefill/decode and TileLang corpus. Publish route and precision by region, whole-unit ownership, PyPTO and PTOAS compile times, the first surplus completion at matched payloads, and executed guard costs. Report incomparable layouts and unproved cases explicitly. Use stock PTOAS and Frontier as comparison schedules. The original access obligations determine correctness. Keep full FIFO-progress verification as a separate diagnostic. Memory placement redesign, new target enablement and a universal physical verifier are separate milestones.

### Implemented revision

The ordinary and mixed planners share byte-boundary queries for the migrated nested-reader crossing and retained child exits. Discovery follows physical accesses and original command cuts. The periodic reader recipe can carry a prefix across skipped visits and zero trips, including a conditional second reader. An independent event proof controls publication and consumption.

Final encoding checks the emitted command schedule after binding IDs. Ordered comparisons of signed floor division by a positive literal can become comparisons against a scaled constant when the threshold fits the original type. The rewrite preserves the original evaluation cut. Recoloring continues to require a separate consumption proof.

The GM footprint extends to qualified A2/A3 FP32 accumulator stores that write full packed rows. The finite peer planner uses relative row coordinates only when all accesses in the alias class have the same original descriptor and a proved disjoint stripe per work iteration. Unsupported layouts, recurrent offsets and unknown alias classes keep the conservative access model. Cached scalar reads still require invocation-wide stability. For task IDs carried through arrays in repeated scopes, the compiler checks which submission each array entry can reach, including overwrites and skipped visits. A potentially aliasing predecessor write also requires a target-qualified visibility guarantee before the reader picks up its task.

In the caller-separated Qwen prefill witness, the row proof removed four FIX barrier sites and 640 surplus completion-to-issue pairs across 24 workers. The overlapping-store control retained the barrier and all 128 required write orders. Both schedules preserved native payloads and consuming-event matches.

## Historical implementation order after the stack review

The numbered stages below describe the region migration. Schedule the following work across those stages, with an independent review and regression gate per change. Review numbers refer to the December 3 stack audit.

| Order | Change and acceptance gate |
| --- | --- |
| First — target contract (#6) | Thread the selected implementation’s backend through macro claims, event-bank bounds, launch limits and ordinary Vec capacity. Consume the existing backend resource catalog. Its A2/A3 and A5 pipeline-event banks currently both have eight IDs; A5 separately declares 32 AIV buffer credits. These resources have different semantics. Preserve target-independent logical IR construction and validate resource-specific legality at the target boundary. Test an explicit 950 handler while the process default is 910, and the reverse. Preserve A2/A3 plans and reject an unsupported native action with its actual target and reason. Production support for A5 operations, VF or SIMT requires its own effect and completion evidence. [Backend resource model](../backend/01-sync_resources.md) |
| First — discovery cost (#7) | Measure suffix statements visited per candidate definition and preparation attempts. Build a last-use index keyed by SSA identity and enclosing sequence position. Include uses nested in later statements. Compare its answers to the old query on adversarial and generated slices; double inputs while checking index construction plus query work. Require identical child selection and emitted schedules. Measure analyzer reconstruction separately before adding a scoped cache keyed by owner, placement, target and caller evidence. [Current suffix scan](../../../../src/ir/transforms/utils/retained_sync_child.cpp) |
| Next — staged token robustness (#4) | Normalize equivalent comparisons against the original induction variable; preserve capture identity across proven transparent scalar definitions. Verify token order in the simplified three-trip and split-K cases against their pre-simplification originals. Keep rejected controls for crossing an effect or moving a capture past another producer. |
| Next — invocation evidence (#5) | Extend root and actual-argument transfer through a pure Graph wrapper first, then a guarded wrapper and multi-caller joins. Require the same fresh-root proof as in a direct call, reject an aliased caller, and keep conflicting launch counts dynamic. Use the existing staged changed-caller tests. Distributed coverage needs a real public entry fixture. |
| Investigate ownership (#2) | Audit the owner of every function and helper in the emitted PTOAS unit, the actual downstream flag, and the resulting native source. Compare automatic zero-flag, authored barrier-only and mixed-owner units. Propose a marker-independent contract only where the backend can explicitly select a single qualified owner. Preserve local native prerequisites at programmer-authored cross-core operations. |

**Deferred decisions.** Keep placement and allocator feedback (#3) outside this revision. Keep the universal final-body verifier (#1) as a design option. For each new rewrite, identify the last C++ proof, what it covers, and which mutations its tests reject. A reachable invalid final schedule or an uncovered invariant on a migrated route justifies a targeted check there. Decide separately whether multiple such gaps warrant one universal verifier.

### 0. Freeze three independent comparisons

Start from placed Buffer IR. Record payload order and physical views, caller bounds and alias assumptions, native claims, route per region, and build pins. Compare (a) required completion-to-issue pairs against an independent access oracle, (b) pairs actually ordered and directional event lifetimes, and (c) executed synchronization-only guards, integer divisions, flags, barriers and code size. Use the same worker and input on each side. Mark payload mismatches and downstream fallback explicitly in stock PTOAS and Frontier comparisons. Neither comparator defines required order.

At the baseline, the 25 TileLang configurations have 28 leaves: 11 exact, 14 conservative or structured-peer, and three delegated at Buffer selection. Upstream 40-layer Qwen owns 32/32 prefill and 34/34 decode leaves with fallback enabled; exact-only accepts 25/32 and 32/34. Freeze per-leaf identities as well as counts. Use mixed TileLang matmul/add for development, persistent GEMM and a guarded nested loop as independent controls, and both complete Qwen models as regression coverage. Record host compile time and analysis work counters at each gate.

**Additional baseline probes.** Freeze the public `InsertSync → OptimizeSync → Simplify → LowerSync` sequence alongside the unsimplified control. At this revision DDR split-K and two three-trip structured fixtures lower successfully in the control and refuse the simplified first/later guard. A one-trip fixture still lowers. Also count retained-child discovery attempts, suffix statement visits and analyzer constructions on growing straight-line windows. Per-definition suffix walks are visible in the source; use these counters to establish their scaling independently of wall time. An indexed last-use query must preserve lexical scope and uses in nested statements. [Structured binder](../../../../src/ir/transforms/utils/structured_token_sync.cpp) · [Child discovery](../../../../src/ir/transforms/utils/retained_sync_child.cpp)

### 1. Give existing analyzers one region interface

Start at the existing operation contract and placed footprint resolver. Adapt the compact exact and conservative analyses to export their existing facts. Introduce the smallest internal interface that the parent needs. The following is pseudocode for the queries.

```
first_conflicts(region, incoming_access, entry_phase) → guarded issue cuts
completion_before(region, producer_occurrence, issue_cut, path) → proved or unknown
outstanding_at_exit(region, path) → possible readers and writers by physical storage
```

An occurrence identifies a payload, its visit or symbolic iteration distance, and its pipe. Effects retain byte geometry, coordinate basis, access mode, and exact or enclosed precision. An exact selective summary exports the boundary readers and writers needed by the draft for each storage class. A conservative summary records possible accesses and guaranteed completions. Only a proved write covering the relevant bytes can kill an outstanding reader. A known pipe and a safe byte enclosure permit local widening. Missing pipe semantics, implicit effects, or an unbounded native resource claim require an explicit refusal reason. Attach physical event claims and consumption obligations **after** allocation.

The stage 1 adapters serve the existing compact cell crossings and
conservative child debt replay. The compact adapter retains its selected cell
and original visit clock. The conservative adapter retains possible issue
cuts, lexical guards, byte enclosures and slot fibers. Its completion answer
applies to a prefix already issued before entry. The comparable local-byte
query requires a qualified physical mapping to the compact selector. An
unknown extent or ambiguous mapping gives an unknown answer. The
conservative result can still report an enclosed conflict. Physical event
claims stay with the allocator.
[Shared region queries](../../../../src/ir/transforms/utils/sync_region_boundary.h)

**Gate.** Introduce the adapters without changing emitted schedules. Compare every exposed boundary query with the finite access oracle on small programs. Include overlapping roots with different layouts, disjoint slots, a partial write, and a native operation with a reserved event. Route receipts must distinguish an exact local proof, an enclosed crossing demand and a physical allocation refusal. Preserve staged insertion/lowering and caller-fact revalidation. [Placed resolver](../../../../src/ir/transforms/utils/sync_footprint_resolver.h) · [Exact composition](../../../../src/ir/transforms/utils/compact_sync_analysis.cpp) · [Conservative completion](../../../../src/ir/transforms/utils/conservative_sync_completion.h)

**Carry assumptions through ordinary rewrites and callers.** Use the Simplify controls above when defining the identity of a producer and its first consumer. Accept equivalent comparisons and preserve the cut across a pure, independent scalar definition only when dominance and effects justify it. Use an effectful scalar read as the opposite control. For invocation evidence, test identical actuals forwarded directly, through a Graph or guarded wrapper, and through two callers with conflicting facts. Propagate only facts justified by every reaching caller; retain the existing exact launch-count check on staged replay. A direct-IR cached-read fixture currently loses its isolation proof when only its caller kind changes from Orchestration to Graph. [Invocation evidence](../../../../src/ir/transforms/utils/sync_gm_invocation.cpp)

### 2. Switch two real callers to composition

**Mixed endpoint first.** In the ordinary driver and peer-local planner, ask the same local analyzer about an eligible region. Import authored communication cuts, native prerequisites, receive-slot accesses and event reservations through the endpoint effect interface. Keep both endpoints in the original compilation unit. For TileLang matmul/add, compare against the same placed computation compiled independently. The cube and vector bodies should recover their demonstrated exact local demands. Attribute any additional ordering to a specific protocol or resource obligation. Require preservation of the authored operations, both endpoints’ verification, and whole-unit ownership. Remove the packaging-only choice of conservative analysis for this migrated class.

Event-only FFTS endpoints with entry acquires and exit publications now use the
ordinary exact planner. The peer importer checks the original cut and operands,
and the local plan keeps the same parameter positions. The Group call transfers
the caller's worker bounds, exact width when uniform, and GM isolation for the
actual endpoint formals. Both plans must bind before the mixed unit can publish
exact ownership. Interleaved communication, managed receive slots and cache
publication continue through their existing qualified paths. The two TileLang
matmul/add programs match their standalone local completion frontiers on all
192 endpoint runs. Each Cube worker removes 30 extra completion-to-issue pairs
from the previous plan. Vec frontiers and authored cuts stay identical.
[Endpoint composition](../../../../src/ir/transforms/utils/peer_local_plan.cpp)

**Nested loop second.** Compose sequence boundaries in issue order. At a conditional join, union possible outstanding accesses and retain only guaranteed completions on every reaching path, or keep exact guarded alternatives when their conditions are proved. At a loop, check first entry, recurrence, zero trips and exit. For example, if a branch skips reading slot 0 on the last inner visit, an earlier visit may still supply slot 0’s last reader. Before an epilogue overwrite, query that reader’s completion at the overwrite cut. Deleting the required handoff must make the oracle fail. A second reader on another slot should retain its overlap. Widen only the crossing relation when the visit or alias proof fails; label the composite exact only when both internal and crossing demands are proved exact.

The ordinary and imported peer paths now ask the same slot query at the
nested boundary. Within a qualified arm the last same-pipe reader captures
the earlier reads of that slot as well. A skipped arm leaves the incoming
prefix live. The executable recipe accepts one periodic capture arm and one
following overwrite. Disjoint reads on either arm remain outside that
capture. The peer binder supplies its original native effects and reserved
event IDs to the same consuming allocator.
[Reader boundary and token recipe](../../../../src/ir/transforms/utils/regional_reader_sync.cpp)

**Gate.** Exercise both branch arms, zero/one/multiple visits, two reader issues on one path, wraparound, and the unchanged peer epilogue. Use the same summary in a standalone nested loop and an authored endpoint. Remove the superseded child query or candidate for the migrated cases; name the unmigrated caller before retaining a parallel path. Keep existing exact and conservative solvers behind the interface while they serve distinct proof classes. [Ordinary selection](../../../../src/ir/transforms/token_sync.cpp) · [Peer planning](../../../../src/ir/transforms/utils/peer_local_plan.cpp) · [Slot-order tests](../../../../tests/ut/ir/transforms/test_peer_loop_slot_order.py)

**Gate for migrated routes.** Reuse the finite, closed-prefix and guarded-plan verifiers where applicable. On the new region path, exercise removal of a required barrier, moving a WAIT onto a skipped arm, and collision with a native reserved ID. Distinguish a failed proof from a counterexample. Keep programmer-authored cross-core progress separate from the target’s documented local completion guarantees. [Finite checks](../../../../src/ir/transforms/utils/token_sync_lowering.cpp) · [Guarded replay](../../../../src/ir/transforms/utils/physical_sync_tape.cpp)

### 3. Recolor at fixed demand, then fold guards

At the allocator that owns the placed command schedule, expose eligible IDs, reserved IDs, and ordered consumption for each directional transfer across region boundaries. Keep payloads, command cuts and logical matches fixed. Try the current assignment and bounded alternatives that give equal commands at adjacent phases the same literal ID. For every shared ID, prove that the old WAIT consumes the old SET before the next SET can publish, including entry, recurrence, skipped paths and exit. Check native reservations and virtual-to-physical matching. On budget exhaustion or failed proof, retain the verified assignment. Run the existing bound-command guard folder and measure its output.

**First witness.** For LM head, mapping outer MTE1→MTE2 IDs 4–7 onto inner IDs 0–3 in order preserved payload frontiers on 96 host cases. Four of 24 bijections passed the sampled lifetime check. Mapping old ID 6 and the next ID 0 together gives a negative control on worker zero with zero valid rows. The implementation must prove reuse over the admitted domain. Replaying the 96 cases is an independent regression. Keep the zero-row M barrier that orders the previous accumulator chain before the next initializing matmul.

**Implementation.** For banks of literal family IDs, the allocator uses the original token publication grammar to prove that each consumer completes before the next producer issues. Repeated transitions use symbolic occurrence frames. An incomplete inventory or exhausted proof budget retains the incumbent. Every invocation case must admit the same merge. The compiler folds adjacent exclusive flag guards in the final shared payload body, after loop specialization and scalar-case fusion. An inline coordinate subtraction needs a nonoverflowing range at the original cut.

**Prefill result.** Host replay covered all 24 workers with 0, 1, 7 and 16 valid rows. The four MTE1→MTE2 merges reduced eight IDs to four and lowered sync-only branch evaluations from 316,536 to 160,776. Every case used fewer branch evaluations and kept the same seven native loop sites and visit counts. All 626,184 SET→WAIT matches, command cuts, payload completion frontiers and 864 barriers agreed. Native C++ went from 38,060 to 35,735 bytes. The symbolic proof rejected the old 6+0 pairing.

**Controls.** The separate decode LM head reduced synchronization branch evaluations from 111,744 to 72,864 across 48 worker/window cases. Persistent GEMM kept byte-identical native C++ with PTOAS sync insertion disabled. All 20 persistent GEMM workers matched command cuts, payload frontiers, and 83,416 SET→WAIT pairs.

**Gate.** Run the same allocator on persistent GEMM, under event pressure and with native reservations. Compare original demands, both directions of payload-frontier difference, flag matches and all event lifetimes. Count guards *after* folding. Fewer IDs alone do not justify selecting an assignment. Do not add a reverse acknowledgment during this fixed-schedule experiment. [Allocator](../../../../src/ir/transforms/utils/physical_sync_allocation.cpp) · [Bound guard folding](../../../../src/ir/transforms/utils/fold_uniform_sync_branches.h)

The selected event assignment is folded after scalar-case payload fusion.
Every reaching allocation case must certify reuse before two IDs can be
merged. Prefill LM head uses four MTE1→MTE2 IDs in place of eight. Across 24
workers and four valid-row counts its synchronization-only guard evaluations
fall from 316,536 to 160,776 with identical command cuts and payload
frontiers. The batch-17 decode LM head uses four IDs in place of five and
saves 810 guard evaluations per worker and chunk. An earlier implementation
increased prefill guard evaluations more than sixfold despite producing
smaller C++. The acceptance gate checks executed guards on the original
loop structure. Persistent GEMM preserves its rolled schedule in this step.

### 4. Measure the tradeoff before exposing a policy

Compare the rolled plan, recolored-and-folded plan, and bounded peeling or period unrolling with identical executed payloads and demand. Reuse the existing schedule growth budget. Report duplicated payload sites, executed guards/divisions/commands, compile time and native text bytes. A two-trip loop is a control for code growth; a large or unknown trip count exercises the budget refusal. Favor an equivalent encoding that improves a measured cost without degrading another. Where costs disagree, retain the baseline pending measurement. [Schedule policy](../../../../src/ir/transforms/utils/physical_sync_schedule.h) · [Fixed-schedule regressions](../../../../tests/ut/ir/transforms/test_fixed_schedule_guard_folding.py)

The host experiment used the accepted physical owners with PTOAS synchronization insertion disabled. The fixed-ID folder found the same encoding for both controls. Independent replay checked all 40 residual RMS layers and all 20 persistent GEMM workers against the rolled body. The measured variants below preserve payload operands, completion frontiers, command cuts, SET→WAIT matches and causal reuse.

| Physical encoding | Static payload sites | Executed sync guards | Generated C++ bytes |
| --- | ---: | ---: | ---: |
| Residual RMS, rolled | 18 | 800 | 20,425 |
| Residual RMS, two trips unrolled | 32 | 0 | 24,220 |
| Persistent GEMM, rolled | 162 | 65,792 | 91,999 |
| Persistent GEMM, first inner visit peeled | 165 | 65,280 | 92,426 |
| Persistent GEMM, one inner loop grouped in pairs | 166 | 65,792 | 93,089 |
| Persistent GEMM, existing forced boundary policy | 216 | 47,360 | 98,965 |

The forced boundary policy specialized nine inner loops and exhausted the 56-payload growth budget. The debit counts placed IR sites before dead arms are removed, so native emission added 54 payload sites. Its control debit was 3,149 expanded nodes out of 4,096. The existing periodic policy declined these original token families. The separate test-only phase encodings charged conservative growth bounds before copying a body. The two-trip fixture declined a one-million-trip expansion on size and a dynamic stop without a trip-count proof.

Medians over five local runs for residual RMS rolled and unrolled were 1.61 and 1.86 ms for PyPTO source generation and 49.83 and 50.28 ms for PTOAS emission. Persistent GEMM rolled, peeled and paired measured 6.19, 6.42 and 6.44 ms for PyPTO and 67.05, 67.69 and 70.46 ms for PTOAS. Each replay verified identical division and synchronization command counts for the corresponding function. Generated C++ size and host emission timings are reported separately from device object size and execution latency. The two-layer device residual fixture was generated from its own placed views and replayed at both valid layer indices.

Only then experiment with one stronger boundary handoff. List the exact additional producer completions forced before each affected consumer, their execution frequency, and the first consumer on the critical path that could lose overlap. A drain must satisfy all original demands and event obligations. Classify its extra order separately from conservative analysis caused by uncertain effects and from extra order required by event scarcity. Keep the exact-demand result available as the reference.

The separate GEMM handoff added an M→MTE2 SET and WAIT immediately after the first inner reduction. Each of 256 active waves added two completion-to-issue pairs from its final `TMATMUL_ACC` to the next two `TLOAD` operations. The first load lies on a dependency path to the original output store. Four skipped waves issued no handoff. The original matches and cuts agreed and the new bank reuses were causal. The selected AIC catalog admits ID 0 for that direction and the selected native macro implementations reserve no IDs there. The stronger handoff remains an experiment.

**Device decision.** Compare one change per arm at fixed payload order and geometry; use native text hashes, interleaved paired blocks, a same-object control, goldens, and both leaf latency and integrated makespan. Include Qwen and the independent GEMM. A faster isolated leaf qualifies a result for that workload. Adopt a production preference only with reproducible benefit above the control and an understood cost on the holdout. Defer global weights, new user knobs and any default willingness to serialize until the measurements support them.
