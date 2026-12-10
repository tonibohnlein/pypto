# Single-core AutoSync architecture

AutoSync orders asynchronous operations that reuse physical storage on one A2/A3 core. A store can still be reading a tile when a later load starts overwriting it, even if the two tiles have different SSA names. AutoSync works after final placement so it can see that overlap. For each feasible execution it preserves which payloads run, their order and the programmer-authored communication. The emitted loops and guards may change.

This page defines the design baseline for the branch. **Implemented** describes the current compiler. The compact and conservative analyzers implement three shared region queries: first conflicting issues, guaranteed completion at a cut, and outstanding accesses at exit. **Proposed** describes their extension to the remaining planning routes and the subsequent shared resource-plan boundary. The earlier architecture and coverage plans are historical checkpoints. [Regional architecture](39-regional-sync-architecture.md) · [Integration plan](41-general-autosync-architecture-plan.md) · [Revision plan](54-local-autosync-revision-plan.md)

## Who supplies each fact

| Question | Owner and contract |
| --- | --- |
| What does this operation do to its operands? | Buffer IR identifies data reads, writes, descriptor uses, views and borrows. Selection and Tile-to-Buffer lowering must agree on the physical descriptor, including rank, stride and validity. Extend the operation contract when a new form needs these semantics. |
| How does it execute on this target? | The selected backend implementation supplies its issuing pipe or qualified constituent actions, native restrictions, implicit scratch accesses, completion guarantees and reserved events. A hardware exemption applies only under that implementation’s geometry and alias conditions. [Buffer operation and implementation contracts](../../../../include/pypto/backend/common/buffer_sync_contract.h) |
| Which bytes does this occurrence access? | Placed-footprint analysis combines the descriptor with physical origin, layout, slot selection, active extents and facts valid at the original use. Distinct allocation roots can overlap. Axis-relative ranges can prove disjointness only in comparable physical coordinates. A possible write creates an obligation. Clearing an older obligation requires proof of overwrite coverage. Uncertain geometry needs a sound enclosure or a qualification refusal. [Footprint resolver](../../../../src/ir/transforms/utils/sync_footprint_resolver.h) |
| What can a caller or peer establish? | Invocation analysis can supply bounds, provenance and GM separation valid for every relevant caller. External GM arguments may alias by default. FIFO transport supplies the selected slot and borrow lifetime. Ordinary payloads beside a receive still use the ordinary operation contract. Authored pushes, pops, frees and signals retain their protocol semantics. |
| Who chooses and owns the commands? | The local planner constructs completion requirements. Physical planning accounts for the finite directional event pool and native claims. The compiler publishes ownership at the downstream insertion boundary. A mixed AIC/AIV unit requires both endpoints to qualify before disabling PTOAS insertion for the unit. The Group supplies context for these local proofs. Global FIFO protocol design and progress remain the programmer’s responsibility. [Ownership modes](../passes/59-realize_sync.md) |

## Local effects at an authored communication boundary

An AIC and an AIV use the same dependence rule. A payload issue must observe completion of every conflicting prior access unless a qualified native operation already provides that order. The selected implementation supplies the pipes, byte accesses and native guarantees for its core. The Group supplies invocation facts and identifies which endpoints share a downstream compilation unit. Each endpoint keeps its own queues and local event banks.

For placed Buffer payloads, `SyncFootprintResolver::QualifyPayload` checks the native variant and its placement. `ResolvePayload` returns the explicit operand footprints and implicit workspace effects at the original issue. A workspace can reserve more bytes than an instruction touches. Ordinary and mixed import use the touched range for storage demand and the whole reservation for placement checks. The mixed importer additionally binds a popped view to its receive slot and tracks readers through reuse. GM rectangles can establish disjointness only when both transfers have a comparable descriptor and coordinate basis. [Placed operation interface](../../../../src/ir/transforms/utils/sync_footprint_resolver.h)

A cached scalar GM read illustrates the division of responsibility. Its native pointer load produces a ready scalar, so subsequent address arithmetic can use that value. A separate proof excludes writes through every possible alias during the dispatch. For ordinary leaves the compiler follows direct launches and positional SPMD forwarding to the orchestration actuals. It checks every writer, including conditional writes, and revalidates the proof when it binds a staged token program. For paired endpoints the write inventory includes both participants. A proved static tensor extent bounds the address of an in-bounds access but supplies no bound for the value loaded from the table. [Invocation evidence](../../../../src/ir/transforms/utils/sync_gm_invocation.cpp)

Tuple provenance follows each tensor element through its SSA definitions, including branch and loop joins. A repeated definition invalidates the affected facts. A direct fresh allocation can still be separated from an opaque handle bound earlier in the same statement list. Distinct formal names and aliases of an earlier allocation supply no such proof.

A cached GM read also needs a stable source during its invocation. The caller analysis maps writes of the selected Buffer implementation back to declaration-relative storage roots, substitutes actual arguments at each Group and SPMD call, and retains hidden effects whose reach is unknown. A qualified transport operation can contribute writes to its bound GM workspace. A conservative summary can contain both identified destinations and unknown writes. Distinguishing those cases lets independent callers reuse one summary and still reach different ownership decisions. [Invocation evidence](../../../../src/ir/transforms/utils/sync_gm_invocation.cpp)

For each possible writer, the caller proof checks both submission orders. An earlier writer must make its result visible to the reader's scalar cache. A later writer must wait until the reader finishes. Under A2/A3 TensorMap and RingBuffer, a completed MTE3 or FIX write can supply the first guarantee when a dependency holds the reader until the write has finished and the executor invalidates the cache at pickup. A producer eligible for early dispatch can allow pickup before completion. The dependency doorbell still orders execution, but this path needs separate visibility evidence. Automatic tensor tracking also requires tracked accesses to the same descriptor at both ends. [Runtime producer lookup](../../../../runtime/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/dep_compute.h) · [Core executor](../../../../runtime/src/a2a3/runtime/tensormap_and_ringbuffer/aicore/aicore_executor.cpp)

The occurrence query follows one possible execution of the writer or reader through authored task IDs, relays and indexed dependency arrays. It checks each feasible reaching binding at a branch and follows loop-carried IDs through first entry, recurrence and exit. Replacing an ID in an array can remove the only dependency on a previous visit. An unsupported statement, exhausted proof budget or missing dependency leaves the affected read unqualified. The analysis consumes the original orchestration and preserves its task graph. [Occurrence proof](../../../../src/ir/transforms/utils/sync_task_occurrence.cpp) · [Task dependencies](../../user/tasks/02-submit.md)

The local effect depends on the authored operation.

| Original operation | Order that local analysis may use |
| --- | --- |
| FIFO receive and free | A receive writes its selected local slot. Free ends the borrow. Outstanding asynchronous readers still require a release before that slot can be overwritten. |
| A2/A3 hard MIX rendezvous | The selected implementation drains earlier local work. Later operations start a new set of outstanding accesses. FIFO cursors retain their positions across the rendezvous. |
| FFTS signal and wait | Direction, issuing pipe, participants, signal identity and counter lifetime determine which publication a wait consumes. A single signal to a peer gives the sending core no returning completion. |

For example, suppose an AIC signals after an MTE1 read and the participating AIV lanes reply after consuming that signal. A matching wait on the AIC can order a later local overwrite if the protocol establishes that **this** reply belongs to **this** request. For the checked straight-line mode-2 exchange that requires exclusive, initially empty counter banks, matching participants and original cuts, and a source prefix that excludes intervening MTE1 work. The persistent runtime supplies the FFTS base address without certifying the initial counts. Production therefore retains the local dependency. The replay test supplies the missing premise explicitly and checks the resulting order. Local flag consumption before reuse is checked separately. [Authored protocol qualification](../../../../src/ir/transforms/utils/peer_fifo_pair.cpp) · [Round-trip controls](../../../../tests/ut/ir/transforms/test_authored_round_trip.py)

Both importers can use a GM partition proved from every caller. A reference with unknown aliasing keeps the shared conflict cell. The structured representation can compare transfer rectangles on the same original GM descriptor. A runtime-valid transfer recovers its full rectangle only when the actual active shape is proved at the transfer cut. For qualified A2/A3 FP32 FIX stores, the finite planner can represent exact full-row coordinates within one work item when every access in the alias class uses the same packed descriptor. A strictly advancing original work loop and a proved per-item row stripe establish disjointness between items. Absolute GM byte addresses and event consumption require separate proofs.

The finite importer and structured importer still have different control-flow representations. The finite analysis can use explicit visit and slot coordinates. The structured analysis can propagate effects across guarded paths and bound their union. Sharing physical effects makes their input comparable. Replacing either planner also requires reproducing the other's boundary occurrences, skipped paths and event lifetimes. An unsupported input must retain its recorded qualification failure through the final decision to own or delegate the emission unit.

## From accesses to an executable plan

Ordinary placed Buffer leaves try exact demand with either GM alias policy. The importer requires a scalar range when it uses that argument as an address coordinate or a dynamic allocation extent. Caller evidence determines which pairs of tensor arguments can overlap. With unknown relative base addresses, a single schedule must satisfy the union of the conflicts possible across those placements. Accesses through one argument retain their relative byte offsets. When the exact analysis cannot represent the effects or the target cannot realize its plan, the selected fallback policy governs the next attempt. [Exact import and regional fallback](../passes/59-realize_sync.md)

1. **Construct demands.** For each admitted execution, an earlier conflicting access must complete before the later payload issues. Conflicts include read-after-write, write-after-read and write-after-write on overlapping physical bytes, subject to the selected native guarantees. Include supplied ordering constraints. The exact route reduces demands relative to its admitted access model and native order. The conservative route propagates possible outstanding accesses and guaranteed deliveries across branches and loop backedges, including the zero-trip path.
2. **Choose captures and waits.** A logical completion token can serve several consumers. A pipe-prefix record captures the work issued on its pipe up to that cut and the completions already acquired there. The consumer must receive the required prefix before its first conflicting issue. An earlier capture can free later independent producers, but every subsequent consumer that relied on the original prefix still needs its prerequisite. A same-pipe hazard may require a local barrier.
3. **Allocate and emit.** A hardware wait consumes a publication. Reuse of an event ID requires the previous consumption to precede the next publication on that direction and execution instance. Account for native reservations, generated reverse acknowledgments, skipped visits and invocation closure. A repair that adds order or guarded commands needs a new feasibility check. Ownership is transactional on refusal. In per-function mode PTOAS may still run with insertion enabled and skip explicitly synchronized functions. [Physical realization](15-physical-demand-realization.md) · [RealizeSync](../passes/59-realize_sync.md)

**Implemented routes.** The public token route uses `InsertSync → OptimizeSync → LowerSync`. The ordinary-leaf driver shared with `RealizeSync` exports the first valid logical plan independently of event capacity. Both entry points use the same initial payload and caller evidence. Lowering interprets the actual tokens and performs physical planning. The fused driver can try a permitted replacement after a binding refusal, while preserving the earlier analysis and reporting the failed stage. Peer planning also has a finite route that allocates directly and a structured route that exports logical prefixes. A change to storage, native variant, payload order, control or target invalidates any proof that depends on it. [Logical stages](../passes/60-logical_sync_pipeline.md) · [Peer planning](../../../../src/ir/transforms/utils/peer_local_plan.cpp)

The exact local chain route covers an AIV leaf with one sequential,
constant-trip payload loop. Its body is straight-line or runs only on a suffix
selected by comparing the original induction variable with a ready invariant
threshold. Each payload has one exact stationary Vec byte interval. At every
adjacent pair, including the end-to-start edge across visits, the intervals
overlap, at least one access writes, and the endpoints use different pipes.
Every such pair requires completion before the next issue. Since these edges
already order every pair of executed payloads, any possible GM conflict is
transitive. This proof leaves original DMA operations and their readiness and
native contracts in place. It supplies demand families and local byte
witnesses. GM point selectors remain unavailable on this route.

`InsertSync` exports one current-cut record and wait for each demand family.
The loop-back pair is active only when the preceding visit exists and ran the
body. The `exact_local_chain` policy marker selects the current-cut token
binder after serialization. It checks the actual token uses, native resources,
and event reuse. When the handoffs form a pipe cycle, each consuming wait
precedes the next publication on that same pipe. The verified suffix and
history guards extend this order across visits, so one directional bank per
static pair suffices without a return acknowledgment. A binding refusal leaves
the original demand certificate available in the audit.
[Analysis and export](../../../../src/ir/transforms/utils/exact_sync_chain.cpp)

The exact structured chain extends this certificate to guarded sequences and
forward sequential loops. It qualifies DMA and scalar payloads using bytes
that the selected implementation must touch in placed Vec memory. At each
payload, every possible preceding effect needs an overlapping byte and at
least one writer. Analysis retains the incoming alternatives through skipped
arms and zero-trip loops, and includes the last effects of nonempty visits at
each loop entry. Per pipe and access mode, the interval with the smallest
end and the interval with the largest start suffice to prove overlap with
every possible predecessor. Consecutive scalar payloads can use qualified
native scalar order. A failed adjacency proof leaves the other synchronization
routes available.

The exported plan carries the last executed pipe through ordinary branch
results and loop arguments. At each payload, it issues a record and wait
from the actual preceding pipe only when crossing pipes. The commands are
together at the consumer cut, where the execution of that consumer is already
known. Lowering checks the matched commands, the native resource claims and
the order from each consuming wait to the next publication before sharing a
directional event ID. Both logical export and physical binding retain their
own refusal stages. [Structured analysis and export](../../../../src/ir/transforms/utils/exact_structured_sync_chain.cpp)

For a qualified nested A2/A3 vector loop, the parent can request the last reader
of a fixed local byte slot on one pipe before an overwrite from a different
pipe. The child supports a zero-based unit-stride loop with a constant-period
residue guard and an optional ready Boolean gate. The transfer selects the last
taken read from the physical bytes touched by the guarded path. It recognizes a
second reader reached through a conditional join and leaves disjoint statements
outside the capture. A false or skipped visit leaves the incoming reader unchanged,
including a zero-trip loop and visits after a previously taken read. If neither
the incoming arm nor the child reads, the invocation has no crossing. An
unproved guard or a potentially aliasing later access retains the conservative
prefix.

The parent checks the replacement against all outstanding storage debts.
It credits only reads of the requested slot, so completion of unrelated bytes
or an incidental relay cannot justify the change. Where the wider prefix
covered an existing same-pipe requirement, the parent can restore that service
at its original consumer and recheck the result. Existing retained child
fragments keep their internal commands. The logical fragment carries the
selected token to the overwrite. Physical lowering rechecks the supplied token
carry and activation, then reserves a directional ID for the guarded SET and
WAIT. An existing reverse acquire can prove reuse across outer visits.
Otherwise, a guarded reverse acknowledgment closes that lifetime.

The compact planner can pair an ordered sequence of matrix initializations with the corresponding accumulator updates. Each pair must use the same physical input slots and destination in both arms, and each accumulator must be distinct. Two pairs can read a common weight tile. In the primitive conservative planner, a load that alternates between two slots can skip a reader-prefix wait on odd visits when replay covers every conflicting issue, including visits that skip a reader. [Shared-weight GEMM tests](../../../../tests/ut/ir/transforms/test_shared_rhs_sync.py)

## Contract between a region and its parent

Section 8 of the draft distinguishes selective composition, conservative prefix entry wrappers and regional completion. In the exact selective construction (section 5), each physical storage class respected by writes exports its first and last writer, its first reader per pipe before the first write, and its last reader per pipe after the last write. A class with no writer exports the first and last readers per pipe. The child also exposes boundary occurrence identities and queries about which issue and completion events precede which others, including native ordering. These let a parent construct and reduce crossing demands. In the conservative construction (section 6), the parent can keep a closed child’s commands and wrap its entry using sound per-pipe access summaries under the stated entry conditions. Removing a wrapper on the strength of an internal wait requires proof that the wait delivers the incoming completion before the conflicting issue. Regional completion can instead propagate a closed fragment’s summary of accesses around a common completion. The branch’s per-pipe completion summary records different facts. A caller requests only the capabilities its proof uses.

| Boundary | Proposed common interface for finite and structured planning |
| --- | --- |
| Entry and first use | Identify possible physical accesses, their issuing pipes, and the original issue cuts that can first conflict with incoming work. At each cut describe the incoming completions guaranteed by internal records and waits on every path reaching it. Tie each capture to its producer occurrence. |
| Exit and repetition | Export what each pipe has definitely acquired and which accesses can remain outstanding, including readers of individual rotating slots. At a join retain possible obligations from either arm and only guarantees valid on every reaching path. Include skipped iterations, wraparound and epilogue uses. |
| Physical resources | Once resources are planned, expose directional claims, reservations, generated acknowledgments and consumption obligations crossing the boundary. A parent that changes a handoff must recheck storage ordering, event matching, causal reuse and progress under the authored protocol assumptions. |

**Implemented today.** The compact exact analysis selects boundary readers and writers, reduces crossing demands and answers reachability between issue and completion events. For a qualified inlined or retained child, conservative analysis checks incoming completion at each conflicting issue. It snapshots completion at each record and intersects must-deliveries on joins and skipped visits. At exit it projects outstanding readers and writers onto known physical slots. It retains effects from skipped and partial-write paths and widens slot phases that cannot be expressed in the caller. The parent uses these facts to certify entry-service deletions and to select services for later issues. [Compact composition](../../../../src/ir/transforms/utils/compact_sync_analysis.cpp) · [Completion summary](../../../../src/ir/transforms/utils/conservative_sync_completion.h) · [Entry and exit analysis](../../../../src/ir/transforms/utils/conservative_sync_dataflow.cpp)

The compact and conservative analyzers share three internal boundary queries. A parent asks which issues can conflict with an incoming access, whether a particular completion is proved before an issue, and which readers and writers can survive at exit. The compact provider maps a byte in a certified local layout to original occurrences. It accepts an interval when every access treats the whole interval uniformly. The conservative provider can report possible hits within a placed byte interval and which incoming prefixes have been delivered. A partial write can leave an earlier reader outstanding. An unresolved mapping returns an unknown answer, which the parent must carry into its crossing proof. [Region boundary interface](../../../../src/ir/transforms/utils/sync_region_boundary.h) · [Physical byte queries](../../../../src/ir/transforms/utils/sync_region_boundary.cpp)

When a parent queries a repeated region, each surviving access carries its original issue cut, pipe, byte interval and enclosing visits. For example, if a child reads a slot and later overwrites half of it, the reader of the other half still matters at the parent's next overwrite. A conditional overwrite can also leave a reader of the first half outstanding. The boundary therefore unions possible outstanding accesses across arms and intersects guarantees. A finite trace can name the concrete visits. An unresolved trip count retains the skipped path and possible readers across visits. An allocation proof must separately establish that each old event is consumed before its next publication. [Boundary representation and composition](../../../../src/ir/transforms/utils/sync_region_boundary.cpp)

For adjacent straight-line runs on different pipes, conservative analysis can
choose an earlier source prefix at each consumer. It tests the consumer's
physical effects against a bounded source suffix. One wait covers subsequent
consumers on the same pipe until a later conflicting producer requires a longer
prefix. An opaque native claim, scalar payload or control boundary ends the
scan. Within the source run a cross-pipe acquire bounds which record can relay
the required completion. The whole control-flow replay checks for dependencies
that previously relied on the longer prefix, including uses beyond the two
runs. The full-prefix schedule remains available if replay or physical event
allocation rejects the split. A successful split can require an additional
publication and wait. [Consumer prefix tests](../../../../tests/ut/ir/transforms/test_conservative_sync_completions.py)

A qualified inlined straight-line child can publish a completion from its
trailing producer run for a consumer immediately outside the child. The
parent proof credits earlier work on the source pipe and other pipes whose
full prefix the child has already acquired at that cut. The child's internal
waits and entry services keep their original positions.

An inlined child can also reuse a handoff from an adjacent branch arm when
the handoff covers the incoming storage conflicts of the child's leading
pipe. The proof keeps both arms distinct through the child and checks later
conflicts to the loop fixed point. A newer producer on the same pipe can
still require the original pair. On the other arm both commands stay
together under the original predicate or its negation. Physical lowering
checks event reuse and can fall back to the unconditional entry plan.

An entry-only wait on the first payload of a primitive loop can consume a
prefix recorded earlier in its parent. For example, a child load may need the
previous vector read to finish before overwriting its storage. A subsequent
vector fill of disjoint storage can remain in flight. The plan identifies
the parent record cut independently of the child's entry wait. Moving the
record requires both cuts to execute together and the child to have a proved
positive trip count whenever reached. Replay checks the prefix available at
the record against all downstream demands on first entry, on backedges and
through skipped paths. A possibly empty child keeps its guarded entry pair.
Physical lowering can use the original pair if event allocation refuses the
earlier record. [Loop entry regression](../../../../tests/ut/ir/transforms/test_conservative_sync_completions.py)

For primitive loops, conservative analysis can distinguish entry from backedge visits at a write that reuses storage read by an incoming asynchronous pipe. It carries pending storage facts across skipped arms and zero-trip loops and uses the same physical footprint and slot overlap checks on both visits. An earlier delivery covers the reader only on the receiving pipe. A new read creates a new obligation. The solver checks all proposed guards together against the other payload demands before emitting a matched record and wait at the original write cut. If the phase proof fails, insertion keeps the original services. The fused driver can try the original services if allocation refuses the refined plan. [Persistent lookahead regression](../../../../tests/ut/ir/transforms/test_tilelang_gemm_sync.py)

When a repeated producer feeds different physical slots on the current and next visits, insertion can record each required source prefix at its producing cut. The qualification uses the analyzed access sites, canonical storage roots, and slot coordinates. A loop argument carries the next completion, and a skipped last prefetch produces a completed fact. Standalone lowering matches the actual token uses and reserves alternating directional IDs where a forward or reverse consumption spans a recurrence. The reverse handoff and forward record stay at their original cuts. A fill of an unused destination slot can issue early, with any previously relayed same-pipe completion delivered at its actual consumer. [Producer capture tests](../../../../tests/ut/ir/transforms/test_rotating_prefix_capture.py)

### Composing a fixed-trip inner loop across an outer backedge

A writer that wraps around a slot ring needs the last reader of the slot it will
overwrite. A later reader on the same pipe can still be working on another slot.
This optimization applies to a rotating region with disjoint GM inputs and no
retained child. Both loops have literal bounds, start at zero and advance by
one. The outer loop has at least two visits. Within this domain the planner
computes the boundary in four steps.

1. Identify the physical cells by allocation and slot. Require disjoint partitions,
   full-slot overwrites, and the same known number of reader issues on every path. The
   first reader on every path must acquire all operand slots written in its fragment.
2. Project the previous and current outer visits into the existing straight-line
   storage analysis. Each visit contributes up to eight literal inner iterations
   (fragments), with up to eight reader issues per fragment. Alternative arms
   contribute the union of their reads at the same issue position. Two visits
   expose both overwrites within a visit and the wrap across the outer backedge.
   The compiler expands these occurrences only for analysis. Generated payloads
   keep their loops.
3. For each overwrite in the current visit, find the latest conflicting reader
   on the reader pipe. Reuse a completion already acquired by the writer when it
   covers that reader. Otherwise the current transport needs a publication at the
   end of the reader's fragment and a consuming wait at the overwrite. If the
   reader belongs to the previous outer visit, carry the publication across the
   backedge. On first entry there is no publication from a previous visit.
4. Lower the selected handoffs only after checking record/wait pairing and
   consumption before each reuse of a directional event ID. A partial overwrite,
   an ambiguous slot, a skipped reader that changes the issue count, or a demand
   for a capture earlier in the fragment keeps the existing release schedule.
   When releases prove a uniform two-fragment lag, operand readiness can use
   alternating IDs, with the reverse handoff proving consumption before reuse.

For example, suppose consecutive fragments use slots 0 and 1, with two matrix
issues reading each slot. The first overwrite of slot 0 can proceed after matrix
issue 2. Waiting for issue 4 would also complete both readers of slot 1. In the
two-reader regression the required matrix ranks at the first wrap and the next
outer entry are 2 and 6. Adding a third reader changes the ranks. The separate
slot-order and event-reuse checks catch a release that arrives too early.
[Reader selection](../../../../src/ir/transforms/utils/rotating_prefix_selection.cpp) · [Finite storage analysis](../../../../src/ir/transforms/utils/finite_sync_analysis.cpp) · [Executable examples](../../../../tests/ut/ir/transforms/test_rotating_prefix_capture.py)

### Retained children and physical handoffs

For retained children, the physical handoff query compares the original and candidate schedules. It composes first, backedge and skipped visits using the relative order of live payload and wait occurrences. It checks the prefix at every issue and consuming-event reuse before deleting or guarding a generated entry service. An opaque sibling requires equal queue and event state at its entry and blocks changes beyond it on that path. Physical rearm obligations remain separate from storage completion. [Retained child handoffs](../../../../src/ir/transforms/utils/regional_sync_handoff.cpp)

The closed-prefix allocator can emit an immediate reverse acknowledgment as a fallback. For a complete invocation, a bounded replay may remove that pair after allocation. The replay follows the first and recurring visits of qualified induction-variable guards and checks every reuse of the allocated directional event ID, including reuse by a different static publication. It checks terminal consumption and keeps all logical records and waits at their original cuts. The allocated IDs and reservations stay valid even when an acknowledgment is removed.

The command scheduler can translate first, last, previous and next visit constraints on an original loop to comparisons on its induction variable. Each launch arm must prove the exact trip count for that frame. First and previous use the original start without adding an offset. Last and next use the constant threshold `stop - step`, checked in wide arithmetic. Dynamic bounds or strides without that proof keep the incumbent recipe. The scheduler can also intersect nested then-only guards at a command cut and compare the ordered guarded leaves across launch arms. Commands with different IDs, barriers or order remain distinct. It selects a trial only when the lowered scalar recipes and emitted control improve. Existing scalar bindings share repeated pure expressions within their original command scope.

**Implemented boundary subset.** The fixed-slot guarded reader transfer above
supports last-reader selection and incoming identity across a nested loop. Its
qualification and consuming-event replay are separate from general regional
composition.

**Proposed common contract.** A result identifies its physical storage partition, original occurrence coordinates, admitted execution context and the order that a query describes (required payload order, selected logical order or emitted command order). A selector can return an occurrence, prove its absence or report missing evidence. Reachability between present endpoints is a separate question. Reuse the exact selectors and the conservative summaries through this interface. Return an unmet obligation when a structurally applicable route lacks a requested proof. [Regional query contracts](39-regional-sync-architecture.md)

**When an entry wrapper is legal.** The retained visit must have closed logical event matching, a legal entry cut with ready guard values, and protection for supplied non-storage prerequisites. Physical import must also establish event ownership and consumption before reuse. For example, a SET in one iteration consumed by a WAIT in the next can allow retaining the whole loop while ruling out wrapping each iteration. If the chosen boundary fails these conditions, try an enclosing qualified boundary or report the unmet obligation.

### Two acceptance cases

**Prefill merge.** Three loads fill the current input tiles. In the accumulation arm, three more loads fill disjoint tiles before the first vector consumer, `TMAX`. The internal MTE2→V wait at that consumer covers both groups. The parent can drop an entry flag pair and an MTE2 barrier if replay also covers subsequent uses and event reuse. This frees nine load-completion-to-load-issue pairs per active accumulation. Moving a load destination onto the prefetched bytes must restore the same-pipe order. Initialization and skipped work exercise separate paths. [Guarded alias regression](../../../../tests/ut/ir/transforms/test_automatic_sync_children.py)

**Two-stage receive pipeline.** With two local Mat slots, executed pop number `k` (counting from zero) writes the slot at `base + (k % 2) * slot_stride`. A view of the popped tile keeps that binding when the cursor advances. An MTE1 move reading slot 0 must finish before a later MTE2 pop overwrites slot 0, even when that pop is in the epilogue. Free closes the logical borrow while its asynchronous reader may still be active. A skipped pop leaves the cursor in place. The current planner can deliver completion after the last reader. A more selective plan would capture there and wait at the first actual overwrite, provided it can prove the correct slot and safe event reuse on every path. Test an unrelated move that should remain in flight as well as the required reader-before-overwrite edge. [Slot-order regressions](../../../../tests/ut/ir/transforms/test_peer_loop_slot_order.py)

## Pre-emission verification

The finite token lowerer freezes the target, owning core, native event
reservations, assigned IDs and local barriers before constructing physical
commands. A portable copy embeds the original logical function in the
standard IR serialization. Reload compares the full original function and
binds the numbered logical cuts to the supplied owner. It then checks
consuming uses, legal IDs, native reservations and wait-to-republication
order against the actual tokens. Emission uses the verified IDs directly.

Exact local chains and finite plans share a physical command representation.
For a chain, one original capture or wait selects a fixed script. A finite-Vec
cut can select a different script per activation. Both use the same literal
flag and barrier emitter. The finite-Vec binder checks the emitted scripts
against its verified per-visit tables. Mixed endpoints also check that
reattaching authored synchronization preserves entry and exit positions and
respects the native event reservations. [Placement contract and supported binders](56-local-autosync-region-composition-plan.md#gate-5-implementation-and-host-acceptance)

Finite literal loops can prime and drain a loop-carried flag when its only
in-loop guards suppress the first wait and the last publication. The trial
uses two additional flag pairs to remove those guard evaluations. If other
transfers use the same directional ID, they need a spare ID outside the
loop. The trial respects native reservations and the caller's event palette.
Replay compares the original payload sequence and every completion frontier
in all admitted activations. It also verifies matching publications and
causal consumption before reuse. A failed proof keeps the guarded binding.

The structured materializer consumes assigned families and selected guard
descriptors. Bounded literal-loop schedules with one original copy of each
payload may also freeze detached command recipes by original payload cut.
Reload binds the original variables from the supplied logical function and
qualifies both arms of every recipe, including skipped arms. It checks the
target, native claims and eligible directional IDs, then replays exact
original visits and distinct consuming token uses. Verification never calls
the allocator or the schedule selector. Case versioning, payload clones,
loop-boundary commands and unqualified control continue through their
in-memory plan. [Guarded replay tests](../../../../tests/ut/ir/transforms/test_structured_token_sync.py)

For a nonrotating closed-prefix function without retained children, the
planner also selects acknowledgment and equivalent-arm edits before emission.
It stores the commands by original statement cut and command slot. Rebinding
checks the target and original owner, then verifies the supplied IDs and
matching token uses directly. The bounded path check tracks the publication
that each wait must consume and the causal path to the next publication on
the same bank. A complete invocation carries its required terminal drain
through to the ownership check.
[Closed-prefix replay tests](../../../../tests/ut/ir/transforms/test_closed_prefix_plan.py)

The finite and closed-prefix planners export native reservations and
generated consuming banks separately. A parent binds this inventory to the
original retained child cut and checks it against the child's commands.
Entry qualification and replay use that same inventory. The assigned bank
identifies the destination wait that must be visible to the next producer.
The inventory alone gives no causal guarantee, and a skipped child
contributes no consumption. An empty terminal operation delegates the
invocation drain to the enclosing owner.

Retained children and rotating streams continue to use their qualified
lowering routes. Their current representations do not supply complete
portable cut and resource bindings. Portable closed-prefix snapshots also
refuse control that the bounded consuming-event verifier cannot interpret.
[Physical plan representation](../../../../src/ir/transforms/utils/physical_sync_plan.h)

## Alignment with the synchronization draft

The reference is *Synchronization for Reused Physical Storage*, manuscript revision `7f2f244`, main sections 3–8 under `paper/sections/`. Sections 3–5 fix the payload program, define the required completion-to-issue relation and reduce exact demands. The direct-insertion leastness result has premises, including adjacency of indispensable same-pipe requirements. Section 6 gives conservative coverage and explains why omitting child-entry synchronization using internal deliveries needs a stronger interface than a union of accesses. Section 7 separates fixed-plan allocation from repairs that may add order. Section 8 composes the logical and physical phases. The branch implements qualified instances of these constructions. Global minimality across all admitted conservative and finite-resource plans remains unproved. [Draft repository](https://github.com/tonibohnlein/synchronization_draft)

For a supported same-pipe demand, lowering places the local barrier at the consumer. If the pipe issued independent work after the producer, the barrier completes that work too. The access analysis keeps the original demand so the extra ordering remains measurable.

Compare plans at fixed payload order, operands, physical placement, alias assumptions and invocation boundaries. For execution `e`, consumer occurrence `b` and pipe `p`, `K(e,b,p)` is the rank of the last payload on `p` whose completion must precede `b`’s issue, or zero for an empty prefix. The draft calls the required profile `K₀` and the profile induced by plan `Σ` `KΣ`. A plan dominates another when every such entry is at most the corresponding entry in the other plan. Sum the difference against the required profile to measure excess when that profile is known. Against stock, report separately the pairs each plan adds over the other. A plan that frees a pop while delaying a later load can have a smaller total and still be incomparable. Report static and executed flags, barriers and guards separately. Device timing answers the latency question.

## Alignment with RFC #3375

| RFC boundary | Current branch and intended direction |
| --- | --- |
| Capture and normalization | In the RFC, `with pl.sync.record(after=t) as done:` captures a body. The optional `after` constrains entry, and `done` denotes its completion. Tokens from different pipes can be joined. The branch exposes pipe-prefix records and same-pipe joins. General composition of user records with automatic constraints remains open. Authored transport commands already survive local planning. |
| Dependency construction and simplification | The branch builds demands after placement and simplifies logical tokens. The RFC separates region normalization, dependency insertion, local canonicalization and control-flow simplification, then repeats canonicalization. Minimum-demand reduction belongs to analysis. RFC canonicalization uses local token equivalences. |
| Binding, planning and lowering | The branch selects native pipes during qualification and plans resources inside physical lowering or the finite peer route. The RFC assigns pipe binding to `BindSyncPipes`, resource planning to `PlanSyncResources`, and emission of the verified placement to `LowerSync`. Finite and bounded guarded token plans and qualified closed-prefix plans carry target-qualified ordered actions. Their verifiers bind each plan to the supplied original before emission. General case, phase and retained-child transport still use in-memory bindings. |

Preserve independent checks at each boundary. Compare equivalent views and alias controls at the effect boundary, replay payload order and event lifetimes at the plan boundary, and check the emitted ownership manifest against compilation with downstream insertion disabled. Device goldens and timings then test the code that actually ran. [RFC #3375](https://github.com/hw-native-sys/pypto/issues/3375) · [Ownership tests](../../../../tests/ut/ir/transforms/test_whole_module_sync_ownership.py)
