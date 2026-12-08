# Local AutoSync implementation plan after `394204741`

**Proposed implementation order:** recover caller memory evidence, prove read stability across submissions, compose endpoint-local region demands, remove proven excess ordering, then reduce the cost of encoding the selected commands. Each gate has a production witness and an independent control that would fail if the change were unsound. Review and accept each gate before starting the next. [Architecture](53-local-autosync-architecture.md) · [Revision history](54-local-autosync-revision-plan.md)

## Execution and acceptance

The implementer delivers one gate at a time. The accepting reviewer examines the diff, exercises the normal compiler entry point and the negative controls, and records results against the pinned baseline. Gate 1 can finish with a justified ownership refusal when the implementation identifies the remaining writer or hidden effect. Advance to the next gate after reviewing the current result and its remaining obligations. Each gate preserves the original model, alias contract and payloads in comparisons.

## Baseline and scope

Use the unchanged upstream pypto-lib revision `182990263ee87ef29c835ead20a716e3f4aa3d19`, Ascend910, Buffer IR, PYPTO placement, scalar GM DMA enabled, and `conservative_prefix` with may-alias external GM. This policy permits exact analysis. Count AIC and AIV functions as leaves. A mixed compilation unit has one PTOAS insertion setting shared by its endpoints.

| Frozen program | PyPTO-owned leaves | Owned leaves on exact routes | First outstanding obligation |
| --- | ---: | ---: | --- |
| Qwen prefill, 40 layers, batch 1, sequence 256 | 26/32 | 25 | Three attention units read `block_table`. A sibling RoPE submission writes its K-cache output. The compiler needs proof of separation or ordering. |
| Qwen decode, 40 layers, batch 17 | 32/34 | 32 | A repeated attention submission reads `window_seq_lens`. Its SPMD wrapper forwards to a Group whose GM writes are unknown to the caller analysis. |

Under an explicit external disjointness contract the baseline owns 32/32 prefill and 32/34 decode. Use this as a diagnostic control. The acceptance run uses the original may-alias contract. A sound refusal with a concrete unresolved obligation is a valid compiler result. Report how many leaves it leaves delegated. Earlier 66/66 ownership included conservative schedules.

AutoSync owns ordering among the pipes of each endpoint. It can use an existing task dependency or a native operation's documented local completion guarantee. The programmer and runtime own inter-core protocol, progress and distributed dependencies. Preserve every authored communication operation. Publish ownership for a mixed unit only when both local plans and their caller assumptions qualify.

## Gate 1. Summarize GM writes through views and calls

**Deliverable.** Give the caller enough information to ask whether a particular submission can write the storage containing a cached scalar. Implement the summary in the invocation analysis and consume it in `StableAcrossDispatches`. [Current write collector and query](../../../../src/ir/transforms/utils/sync_gm_invocation.cpp)

1. Replace the optional set returned by `NativeDispatchWrites` with a summary that can carry **known writes**, **possible writes confined to identified roots**, and an **unknown-reach effect** together. Preserve the operation or callee responsible for each uncertainty. An empty, complete summary certifies no GM writes.
2. Start at the selected native implementation. Include output operands, read/write operands, implicit GM workspace and runtime-bound effects. Map a qualified reshape, slice or alias to its underlying storage. Root granularity suffices initially. When a view's byte range is unknown, retain the root. Use unknown reach when the possible roots cannot be bounded.
3. At a Group, substitute each endpoint's actual arguments for its formals, then union possible writes over endpoints and reachable arms. Apply the same substitution through SPMD wrappers. Handle reordered arguments and two arguments referring to one root. Cache declaration-relative summaries so facts specific to one call site cannot leak into another. A recursion or work-limit refusal retains its reason.
4. Replace the caller-wide `HasOpaqueManualEffect()` veto with an inventory of manual operations and their GM effects in this gate. Use the selected contract to distinguish read-only operations, writes bounded to particular actuals, and writes with unknown reach. Preserve a conservative refusal when an operation has no usable contract. In the stability query, try proven separation for each known or root-bounded write. Unknown reach remains a blocker unless an applicable ordering and visibility guarantee discharges it. Give ordinary and mixed paths the same diagnostic, naming the read, the enclosing call and the first unresolved effect.
5. Preserve the two-sided tracking invariant as the write summary becomes more precise. `OptsOutOfTaskTracking` already checks manual scope, `NoDep` and opt-out tensor roots for each actual. Only use automatic overlap tracking when both accesses qualify. Explicit dependency edges and runtime-guaranteed creator edges have their own proofs. For a repeated submission, discharge a possible self-conflict in this gate if the complete summary proves every possible write disjoint from the read across the relevant visits. [A2/A3 runtime submission contract](../../../../runtime/src/a2a3/runtime/tensormap_and_ringbuffer/orchestration/orchestration_api.h)

**Acceptance.** Exercise automatic/automatic, manual/automatic, automatic/manual and manual/manual submissions with the same aliased external actual, no explicit edge and no creator edge. Only the automatic/automatic case may rely on overlap tracking, subject to the runtime's actual tracking and visibility guarantees. Repeat with a tensor opt-out and with proven separate storage. Insert a read-only manual operation, a root-bounded manual write disjoint from the read, and an unbounded hidden write in turn. Only the last may prevent certification solely through uncertainty about its reach. Test a permuted mixed Group, a write through a reshape, a separate fresh tensor, an aliased actual and a hidden native write. The positive case should recover the same write set as an equivalent direct leaf. The aliased and hidden-write controls must refuse an unordered cached read. Replay decode with and without external disjointness. Show the substituted write set for `attn_swpipe_spmd` or the exact remaining opaque effect, then record the next ownership decision. [Existing invocation tests](../../../../tests/ut/ir/transforms/test_peer_gm_invocation.py) · [Ordinary cached-read tests](../../../../tests/ut/ir/transforms/test_ordinary_cached_gm_read.py)

### Gate 1 acceptance result

The implementation on top of `394204741` passed 239 caller, mixed-endpoint and local loop tests, including native compilation checks with PTOAS 0.79. All 22 held-out TileLang GEMM tests and all 10 CTest programs passed. The frozen IR replay and fresh 40-layer model compiles agreed. In the may-alias configuration, all generated native C++ units matched the baseline byte for byte.

| Caller contract | Prefill owned, before → after | Decode owned, before → after | Owned units matching the disabled-insertion audit after the change |
| --- | ---: | ---: | --- |
| Ordinary may-alias GM | 26/32 → 26/32 | 32/34 → 32/34 | 26/26 prefill, 32/32 decode |
| Controlled disjoint external allocations | 32/32 → 30/32 | 32/34 → 34/34 | 28/28 prefill, 33/33 decode |

Decode now identifies the AIV store to the K-cache (SPMD formal 2) when qualifying the AIC cached read of `window_seq_lens`. The disjoint fixture discharges that obligation. Under the ordinary ABI the writer and reader can still alias. Prefill's two single-block units retain ownership in the disjoint control. The partial-plan pair delegates because `qkpv_plan` writes formal 4, the **same** `qkpv_order` tensor that partial attention reads in a repeated region. Earlier tracking accepted that case without an occurrence-specific proof. Gate 2 must trace producer-to-reader visibility and reader-to-next-writer order for that tensor, alongside the block-table/K-cache case.

The public may-alias model runs and the controlled disjoint fixture are separate acceptance results. These host checks establish compiler behavior, emitted-unit ownership and reproducibility. Device latency and numerical execution require their own qualification.

## Gate 2. Prove cached-read stability between task occurrences

**Deliverable.** Replace the same-sequence, one-hop lookup in `ExplicitlyOrdered` with a bounded query over authored task dependencies. Gate 1 supplies the candidate writers. The result must explain how the cached read stays valid for the relevant invocation.

1. Index submitted task results and their reaching definitions at each dependency use. First support direct edges and transitive chains through scoped forwarding and relay tasks. Record edge direction. For a predecessor write, require both producer completion and visibility of the written bytes to the consuming PIPE_S scalar data cache. Identify the pinned runtime/backend path providing writeback and input invalidation or an equivalent guarantee for that submission mode and access. Record the target and applicable conditions in the proof. An authored dependency proves execution order alone until this visibility obligation is met. Apply this to the existing direct-edge shortcut as well as transitive edges. For a successor write, establish that the read invocation finishes before the write can begin.
2. Extend the query to branches and indexed task-ID arrays. A fact used after a join must hold for every feasible reaching definition. A store of a new task ID kills the old binding for the affected indices. An unproved index overlap yields an unknown result.
3. For repeated sites, identify both occurrences by loop and relative visit. Distinguish the first iteration, the recurring edge, a skipped iteration and the exit. Never infer ordering between two executions merely because they share a static submit site. Memoize reachability and bound symbolic expansion. Surface the first unresolved edge or alias when the budget is exhausted.
4. Use the per-effect inventory from Gate 1 to restrict a possible manual writer to reachable occurrences. An unknown-reach writer needs ordering and the applicable visibility proof. A formal's input direction alone supplies no disjointness between two externally supplied arguments.

5. Harden both inputs to the proof. A write root that is neither a declaration formal nor a proven fresh allocation contributes unknown reach. Inventory calls with tensor operands in automatic orchestration as well as manual scopes, and use the same operation contracts to classify their effects. Test unknown and read-only calls in both modes.

**Acceptance.** Produce an allocation or dependency witness for prefill's `block_table` versus `rope_kv_cache_spmd` formal 2, or show which admitted occurrences still lack one. Pair a predecessor edge with a supported cache-visibility contract and with a missing contract. The latter must refuse an aliased cached read. Exercise both order directions, a removed relay edge, a task-ID overwrite, zero trips, a skipped producer and conflicting callers. Re-run decode after Gate 1. Recompile both whole models and check their insertion audits. No fixture may acquire a new alias promise to pass. [Caller-correlation tests](../../../../tests/ut/ir/transforms/test_sync_caller_correlations.py) · [Peer scalar-read tests](../../../../tests/ut/ir/transforms/test_peer_scalar_gm_read.py)

### Gate 2 acceptance result

All four fresh 40-layer compiles matched the corresponding Gate 1 build in ownership and generated C++ for every emitted unit. Under may-alias GM, PyPTO owns 26/32 prefill and 32/34 decode leaves. With the existing controlled external-disjoint contract it owns 30/32 prefill and 34/34 decode leaves. All 119 owned-unit comparisons against disabled PTOAS insertion matched across these four runs. The six focused suites passed 241 tests on the rebuilt compiler. The held-out FIFO-pair and TileLang GEMM suites passed 39 more. All 10 CTest programs passed, and the two assertion-enabled native checks were also relinked against the candidate core objects.

The host oracle enumerates all 64 forward-edge subsets on four ordered submission sites in each of four configurations. The configurations cover interleaved writes and reads, predecessor writes with two optional relays and early pickup enabled or disabled, and a later writer with two optional relays. It checks every aliased reader/writer pair by enumerating dependency paths independently of the compiler. Of 256 programs, 134 qualify and 122 refuse.

The pinned prefill caller binds `block_table` to external argument 12. The RoPE writer's formal 2 is a reshape of external argument 14, the K-cache. The controlled disjoint contract separates those allocations. In the ordinary ABI, when RoPE and single-block attention run in the same phase, the generated caller copies the RoPE task ID through dependency array slot zero to the attention launch. That witness covers that phase. The may-alias run also has to exclude a later writer to a potentially overlapping external output. Its first single-block refusal names `lm_head_spmd` formal 1.

Partial attention has a different obligation even in the disjoint control. The caller allocates `qkpv_order` before the chunk loop, then submits `qkpv_plan` to write it on each visit. That producer enables early dispatch. The reader takes the same tensor as an input, and its explicit task dependency comes from the RoPE/merge chain. A previous-producer lookup alone supplies neither a post-write cache invalidation on every permitted dispatch nor a completion edge from the current reader to the next overwrite. The compiler leaves the pair delegated. This is an unresolved ownership proof on the public program. The checks here measure emitted programs and their contracts on the host.

On pinned TensorMap runtime `dcb6a367f`, an unflagged predecessor A prevents early staging of its successor B while A is outstanding. The scheduler gives B's successors early-dispatch credit only after B has published its blocks and passed its own staging gate. Thus in A → B → C, an early-enabled B can pass on an already established pickup-after-A guarantee. If both A and B permit early dispatch, the same chain alone guarantees execution order for C and leaves its cache visibility unproved. The direct and transitive relay controls exercise both cases. The occurrence proof also refuses parallel task-ID collection through scalar or array carries and in-place task-array updates until it can certify the emitted collection semantics. [Dependency wiring](../../../../runtime/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/orchestrator.cpp) · [Dispatch credit propagation](../../../../runtime/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler.h) · [Occurrence tests](../../../../tests/ut/ir/transforms/test_ordinary_cached_gm_read.py)

## Gate 3. Export demands across nested local regions

**Deliverable.** Extend the existing byte-boundary interface used by parent and child. For a queried physical storage class, return entry uses, exit readers and writers, their original cuts and visits, the precision of the answer, and any guaranteed completion the parent can use. Track physical event-consumption obligations separately from memory completion. [Boundary interface](../../../../src/ir/transforms/utils/sync_region_boundary.h) · [Current regional reader consumer](../../../../src/ir/transforms/utils/regional_reader_sync.cpp)

1. Start with straight-line sequences and two-slot repeats. Carry the physical coordinate basis, byte range, phase and guard for each fact. Retire a previous outstanding reader only for the covered bytes and visits. A disjoint slot or an uncertain partial write cannot kill it.
2. At a conditional, retain possible outstanding accesses from every reachable arm and export guaranteed completion only where it holds. At a loop, compose the entry, backedge, skipped path and exit. Use bounded finite replay for qualified small nests and a proved recurrence for periodic cases. Widen only the unresolved storage or boundary relation when a proof fails.
3. Make compact, finite-Vec and conservative producers answer the same parent query. A standalone exact schedule may export an exact child only when it also establishes the crossing facts the parent requires. First migrate one repeated-reader consumer and one mixed endpoint. Remove the old recognizer once the shared interface covers its positive and negative cases.

4. When an authored operation contributes a local completion, require the selected target implementation to identify the pipe, cut, and scope of that guarantee. Preserve the authored operation in place. Pair a qualified guarantee with an opaque operation that has the same protocol role. Only the qualified case may discharge the local obligation.

| Current implementation | Disposition and evidence required before removal |
| --- | --- |
| RegionalReaderSync | Replace the single-slot discovery path behind `QueryRegionalReaderBoundary` with the shared query. Delete the superseded `FindReaderBoundary` / `ComposeReaderBoundary` template once positive, skipped-reader and overlapping-tail controls pass through the new production caller. Retain the token exporter and physical handoff until their consumers migrate. |
| PeerLocalPlan | Migrate one real mixed endpoint to query the same crossing facts as its standalone body. Remove its superseded local inference at that call site. Keep authored cuts, local native reservations and mixed-unit ownership checks. |
| CompactSync | Keep the compact storage/occurrence solver for finite or regular domains. Export through the common boundary query. |
| ExactSyncChain / ExactStructuredSyncChain | Keep their straight-line and structured chain proofs. A mandatory chain may establish exact internal order even with enclosed footprints. Require separate crossing evidence before composing it as exact. |
| ExactFiniteVecSync | Keep finite trace and activation proofs. Qualify export using actual crossing evidence. Gate 5 migrates its eligible physical command encoding. |
| ConservativeSync / ClosedPrefixSync | Keep sound effect enclosures, prefix dataflow and consuming-event closure. Replace duplicated boundary discovery for migrated cases; preserve uncertainty at unsupported boundaries. |

Reviewers should see the removed discovery code in the migration diff, its replacement production callers, and the retained paths exercised by named tests. [Repeated-reader implementation](../../../../src/ir/transforms/utils/regional_reader_sync.cpp) · [Peer endpoint planner](../../../../src/ir/transforms/utils/peer_local_plan.cpp)

**Acceptance.** Compare a body standalone and nested, with two rotating slots, two reader pipes, a conditional tail and a partial overwrite. Remove a required release and require the independent byte and consuming-event oracle to reject it. Verify first entry, recurrence, skipped visit and epilogue. Exercise TileLang dual GEMM and tail GEMM alongside the Qwen attention units. Report precision separately for the body and each crossing boundary. [Region tests](../../../../tests/ut/ir/transforms/test_sync_region_boundary.py) · [Slot-order tests](../../../../tests/ut/ir/transforms/test_peer_loop_slot_order.py)

### Gate 3 implementation and verification

The repeated-reader token exporter and the mixed-endpoint reader-release pass now obtain their conflicting cuts from the same physical byte query. The former still requires a legal place to publish the selected loop-carried token. The latter still checks the allocated native commands and event reuse. The compact provider supplies exact crossings for intervals with uniform access. A retained AIV child can query a bounded finite-Vec trace when the compact provider cannot establish the crossing. The conservative provider preserves possible accesses across branches and unresolved loop visits. Each answer states its own precision. [Boundary implementation](../../../../src/ir/transforms/utils/sync_region_boundary.cpp) · [Repeated-reader exporter](../../../../src/ir/transforms/utils/regional_reader_sync.cpp) · [Mixed-endpoint release](../../../../src/ir/transforms/utils/peer_prefix_capture.cpp)

The held-out regression compiles the same body alone and inside an authored mixed unit. Its finite inner loop selects between two physical slots. The parent has to account for V and MTE3 reads, a conditional partial overwrite and visits on which the reader is skipped. Moving the partial overwrite onto the primary slot tests whether the planner keeps the necessary completion. Separate tests compare the finite provider's first and last accesses with a concrete per-byte interpreter and check which visits of a rotating loop touch each slot. [Standalone and nested regression](../../../../tests/ut/ir/transforms/test_regional_reader_boundary.py) · [Per-byte controls](../../../../tests/ut/ir/transforms/test_sync_region_boundary.py)

In the combined witness, both bodies use qualified storage enclosures. At the outer and inner boundaries the structured query reports an enclosure, and the finite provider reports unknown for this runtime nest. The selected release still identifies a specific producer cut. In the separate finite per-byte control, the boundary itself is exact. A parent cannot treat an inner-loop trace covering several outer visits as a single invocation: finite-Vec declines that export without the enclosing visit. The structured provider can still describe its possible accesses.

A before/after replay of 184 executions found the same 35,590 payload completion-to-issue relations across 2,884 payload visits. The interpreter checked 1,136 event reuses. Recompiling unchanged 40-layer Qwen against the Gate 2 receipts produced byte-identical PTOAS C++ in all 29 prefill and 33 decode units under each alias policy. With may-alias external GM, 26/32 prefill and 32/34 decode leaves are owned. With disjoint external allocations, the figures are 30/32 and 34/34. The reader-boundary change preserves the separate caller-stability decisions.

## Gate 4. Attribute and remove excess same-pipe ordering

**Deliverable.** At fixed payload order and physical views, connect each disputed barrier to the demanded producer-completion and consumer-issue pairs, or to an event lifetime it protects. Record any relation it adds beyond those obligations.

1. Start with the M barrier in LM head and the V barriers in RMS and merge. Identify the exact native instructions, physical byte overlap, loop visits and intervening readers. Distinguish FIFO issue order from the completion guarantee needed for storage reuse.
2. For an accumulator pair, check initialization versus continuation, qualified geometry, and interference from a FIX read or another M operation. For Vec, check real byte ranges on each visit. A disputed exemption needs a cited native implementation contract or a physical disjointness proof.
3. Put a proven exemption in the shared operation or footprint contract and apply it during demand construction. Reallocate events and replay the emitted schedule. If a barrier remains necessary, record its witness and close that candidate.

**Acceptance.** Pair disjoint row operations with an overlapping read-after-write, and a protected accumulator chain with a small accumulator, reinitialization and an intervening FIX read. Mutation of a required barrier must fail the oracle. For a removal, report both directions of the completion-relation difference and check consumption before event republication. A lower barrier count alone cannot establish an improvement. [Accumulator contract](../../../../src/ir/transforms/utils/compact_sync_native.h) · [Physical oracle](../../../../tests/ut/ir/transforms/sync_physical_oracle.py)

### Gate 4 implementation and verification

Removing each disputed M or V barrier separately from the emitted A2/A3 C++ exposed a physical conflict at every one of 41 static sites in six prefill leaves. The host replay held payloads, operands, allocation addresses and all other commands fixed. It compared producer completion to consumer issue in both directions and checked event consumption before reuse. These are findings for the tested worker and validity paths. A required pipe barrier can also order independent payloads on that pipe.

| Prefill leaf | Sites | Witness when the barrier is removed |
|---|---:|---|
| LM head | 1 M | With zero valid rows, FIX skips the store. Across output tiles, the previous tile's last accumulating matmul and the next initializing matmul write the same 12,288 accumulator bytes. Workers 0 and 23 lose 64 required relations in total. With positive rows this barrier never executes. Decode LM head has no M barrier. |
| Post RMSNorm, RMS reciprocal and its sibling, final RMSNorm | 9, 8, 8, 10 V | Each site loses an overlapping operand on at least one visit. Examples include the square consumed by the row sum and the reciprocal consumed by the row multiply. |
| Partial attention merge | 5 V | The two row multiplies already execute consecutively. The final barrier orders their results before the add. The other sites protect the maximum, subtract, exponentiation and multiply/add chain. |

Across the sampled workers and histories the five merge sites executed 215 times. The single-site removals lost 688 completion-to-issue relations in aggregate, including downstream relations implied by the direct conflicts. These counts describe separate mutations. They cannot be added to estimate removable ordering or runtime savings.

The removable relation appeared in a placed Buffer control. An aligned, single-row Vec insertion wrote bytes `[192,224)`. The conservative planner used the destination tile's enclosure and also ordered a later operation on `[224,256)`. Both the finite-Vec importer and the conservative importer now obtain the touched bytes from the footprint resolver. The destination can retire outstanding readers only within the definitely written row. The proof uses the active extent of the source descriptor, its placed origin and the destination pitch. A static subview can have an independent active extent over the same bytes as a descriptor with mutable validity. The masked native form retains its enclosure. [Footprint resolver](../../../../src/ir/transforms/utils/sync_footprint_resolver.cpp) · [Placed row regressions](../../../../tests/ut/ir/transforms/test_conservative_sync_storage.py) · [Partial overwrite controls](../../../../tests/ut/ir/transforms/test_sync_region_boundary.py)

In the straight-line control, the change removed exactly one completion-to-issue relation and added zero. Moving the read onto the written row restored the required order. A three-visit fixture with both initial loads outside the loop lost two relations and added zero, while the allocated schedule reused events four times, each after consumption. The smaller-accumulator control detects removal of its required M barrier. [Barrier mutation](../../../../tests/ut/ir/transforms/test_physical_sync_realization.py) · [Native accumulator controls](../../../../tests/ut/ir/transforms/test_conservative_sync_child_commands.py)

Unchanged 40-layer Qwen yielded identical planner attributes and byte-identical PTOAS C++ to Gate 3 in all 29 prefill and 33 decode units under each GM policy. May-alias ownership stayed at 26/32 prefill and 32/34 decode. With disjoint external GM allocations it stayed at 30/32 and 34/34. The measurements above concern host ordering. Device latency remains unmeasured.

The target execution contract also supplies the legal local-pipe set when an authored operation guarantees endpoint-local completion. The two host regression suites passed 404 and 368 tests with pinned PTOAS. All 10 CTest programs passed, including separate assertion-enabled reruns of the radix-box and regional-planning checks against the rebuilt core.

The aligned row proof checks the operand types and dense geometries, the column displacement, and both physical byte intervals before certifying either access. For example, an FP32 insert at column 1 has a four-byte displacement. The A2/A3 operation verifier rejects that form, and the shared footprint calculation independently requires block alignment before certifying any exact bytes. A seven-element masked tail at an aligned column remains a separate conservative case.

## Gate 5. Lower a fixed command schedule by loop phase

**Deliverable.** Give finite-Vec and regular-loop emitters the same opportunity to encode already allocated commands by visit phase. Keep event ID, direction, command cut and payload visit available until encoding. [Schedule representation](../../../../src/ir/transforms/utils/physical_sync_schedule.h) · [Finite-Vec binding](../../../../src/ir/transforms/utils/finite_vec_token_binding.cpp)

1. Establish a rolled baseline. Evaluate reusing a predicate at a dominating point, emitting commands inside an existing compatible branch, peeling first or last visits, and unrolling a short loop or one proven period. Use the current schedule descriptors. A predicate computed from a payload result may only be shared after that result is available.
2. Start with the two-trip residual kernel and period-two GEMM. Handle zero trips, partial final periods, symbolic starts, loop-carried values and event-ID immediates. Bound cloned payload sites and expanded control nodes both per loop and across the function. Keep the verified rolled form when a candidate exceeds a budget or lacks an equivalence proof.
3. In `BindCaptures`, hand off the allocated `placements` and `drains` before `Emit::EmitVariants` builds per-cut conditionals. Map each eligible script to its original loop, cut side, invocation/visit activation and ordered commands with bound event IDs. Include empty scripts and exit drains. Feed that inventory into shared loop preparation, which builds `PreparedSchedulePhase` visits and their entry/exit commands. Fall back to the incumbent encoding when a script cannot be represented. Verify the shared result with finite-Vec's existing independent trace readback, including repeated and sparse activations.
4. For the first experiment, retain the production whole-leaf ceilings of 56 extra payload sites and 4,096 extra control nodes. Supply explicit per-loop ceilings no greater than the leaf ceilings. Admit a candidate only if **both** growth dimensions fit **both** its per-loop allowance and the leaf's remaining allowance. Charge accepted clones across cases and nested loops once at their emitted multiplicity. Record before/after budgets and the binding limit for each rejection. Add controls where a loop alone exceeds its cap and where individually admissible loops exhaust the leaf together.
5. Enable periodic candidates first under an experimental scheduling mode for proved inner periods 2–4; include the short top-level case only with fully proved trip count and legal cloning. The production `auto_boundary` mode selects boundary candidates; the policy's `false` field is `no_clone`. Promote a class of periodic candidates only after equivalence, aggregate size, compile-time and paired latency gates pass on that class and its held-out controls. [Policy fields](../../../../include/pypto/ir/transforms/utils/compact_sync_analysis.h)
6. Expand the chosen encoding back to original visits. Verify the same executed payloads, flags, barriers, IDs, cuts and event lifetimes for every admitted case. Extend the existing fixed-schedule verifier for an unsupported transformation before enabling it. Include a deliberately moved wait as a failing control. [Tape verification](../../../../src/ir/transforms/utils/physical_sync_tape.cpp)

**Acceptance.** Compare the two-trip residual, persistent GEMM, decode projection and partial merge, plus an irregular tail. Record static command and guard sites, dynamic predicate evaluations and divisions per worker, compile time and native text bytes. State worker coverage. Select candidates for paired device timing only when the native objects differ. Use matched payloads, a same-object control and correctness checks before promoting a production default. An outer-loop drain that adds ordering belongs in a separate experiment with its own completion-relation delta.

### Gate 5 host implementation and results

The experimental `experimental_loop_phase` policy runs after event assignment. Compact scheduling can split a literal two- to four-visit top-level loop, or group inner visits by a period of two to four. Pure scalar coordinate definitions and slot selections stay at their original cuts. A phase describes the original ordinal interval and residue. The encoder intersects that set with each endpoint's activation. Finite-Vec hands the allocated cut scripts, including empty activations and exit drains, to the phase preparer before building guard trees. Sparse work with a carried active count retains its rolled loop and exit guard.

The experimental defaults allow 28 additional payload sites and a bound of 2,048 control nodes per loop, and 56 and 4,096 across the leaf. Control accounting conservatively charges the candidate's expanded node bound. Candidates that clone payloads also require a comparison of the emitted visits against the rolled encoding of the same allocation. That check compares each payload and its operands, and each ordered command at its original cut, including literal event IDs. Finite-Vec independently reads back its activation traces. The experiment is available through the binding audit. Production uses `auto_boundary`.

On the unchanged upstream Qwen model and two TileLang GEMMs, the emitted C++ from the production policy matched the Gate 4 build. The following counts come from replay of the C++ control flow on the host. A sync-only guard contains commands and no payloads. The rolled control and trial use the same allocator settings.

| Leaf | Worker and input coverage | Dynamic sync-only guard evaluations, production / rolled / trial | Trial outcome |
|---|---|---:|---|
| Decode residual RMS cast | 40 layer indices | 800 / 1,120 / 0 | Fully specialized both visits |
| Decode Q projection | 50 workers at layers 0 and 39 | 7,400 / 41,800 / 41,800 | No eligible inner period |
| Prefill partial merge | 48 workers at three history/branch inputs | 19,744 / 19,744 / 19,744 | Retained the rolled schedule |
| Persistent GEMM | All 20 workers | 970,240 / 1,020,416 / 1,020,416 | Control bound 2,172 exceeded the per-loop allowance of 2,048. With a 4,096 allowance the tape proof declined the candidate |
| Swizzled tail GEMM | All 20 workers | 356,800 / 506,880 / 506,880 | Tape proof declined the candidate |

In all 324 scenarios the payload/command tapes matched, including flag consumption before reuse. For the residual kernel the rolled/trial static counts were 14/0 sync-only guards, 16/24 SET sites, 16/24 WAIT sites and 5/9 barrier sites. Cloning increased source size from 19,016 to 24,220 C++ bytes. Executed commands and the number of divisions matched. The other four trials produced the same C++ as their rolled controls. Whole-model production recompilation preserved all unit source hashes under both GM contracts. With may-alias GM, ownership was 32/34 decode and 26/32 prefill. With separated external allocations it was 34/34 and 30/32.

Both GEMM refusals first encounter a freshly bound scalar for the same outer-loop parity expression. Matching that definition alone is insufficient. Within an expanded visit the rolled body defines an intermediate INDEX value at a position where the candidate already selects a Mat buffer slot. The verifier compares local definitions in visit order and cannot certify those encodings. A separate nested period-two positive control replays a compact schedule through its odd final visit. Removing that visit or moving a wait across a payload fails verification.

Measured host compile times below are milliseconds, medians of three runs per encoding with alternating arm order. The first number measures planning and physical binding from placed IR. The second measures PTO emission and PTOAS C++ generation. The measurements exclude model lowering and device compilation.

| Leaf | Rolled planner / emission (ms) | Trial planner / emission (ms) |
|---|---:|---:|
| Decode residual RMS cast | 10.4 / 55.2 | 14.1 / 53.9 |
| Decode Q projection | 194.7 / 56.6 | 194.5 / 57.6 |
| Prefill partial merge | 300.8 / 61.0 | 297.5 / 72.3 |
| Persistent GEMM | 73.6 / 57.6 | 81.8 / 58.0 |
| Swizzled tail GEMM | 45.9 / 56.2 | 52.2 / 56.4 |

Native executable size and latency require the 910B2 run. The task includes matched rolled and specialized arms, a production reference, and a same-native-object control. [Device task](../passes/device-task-loop-phase.md)

## Reproduction and review record

Run the host gates against the configured build and pinned PTOAS. Use fresh output directories for every whole-model compile. The commands below assume the repository root, an initialized Python environment, and a shell variable `QWEN_LIB` pointing at the pinned upstream checkout.

```bash
ctest --test-dir build -j1 --output-on-failure
python tests/lint/check_function_attr_key_parity.py
python -m pytest -n 0 -q tests/ut/ir/transforms/test_peer_gm_invocation.py \
  tests/ut/ir/transforms/test_ordinary_cached_gm_read.py
python -m tests.ut.ir.transforms.qualify_qwen_whole_model \
  --library "$QWEN_LIB" --output "$PREFILL_OUT" --entry prefill --layers 40 \
  --batch 1 --sequence 256 --mode pypto --policy conservative_prefix \
  --gm-alias-policy may-alias --scalar-gm-dma --audit-ptoas-insertion
python -m tests.ut.ir.transforms.qualify_qwen_whole_model \
  --library "$QWEN_LIB" --output "$DECODE_OUT" --entry decode --layers 40 \
  --batch 17 --mode pypto --policy conservative_prefix \
  --gm-alias-policy may-alias --scalar-gm-dma --audit-ptoas-insertion
```

Set `PREFILL_OUT` and `DECODE_OUT` to distinct unused paths. Limit local build, test and codegen concurrency to the machine's aggregate worker allowance. In each gate's review record include compiler and library revisions, target, alias policy, changed compilation units, baseline and candidate evidence, and any unresolved obligations. Compare PyPTO, stock PTOAS and the Frontier prototype on identical placed payloads where available. Label fallback plans, differing payloads or views, and unavailable native results explicitly. Retain the first failing witness if a gate stops. Reopen demand analysis only when the evidence identifies a missing or unnecessary ordering relation.
