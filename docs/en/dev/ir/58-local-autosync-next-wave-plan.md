# Local AutoSync after upstream integration

The reference build is `7d4b44272` on `codex/pypto-autosync-clean`. The inputs are unchanged upstream Qwen3-14B and the placed TileLang GEMMs. The compiler owns synchronization within each A2/A3 endpoint. Programmer-authored cross-core commands supply only their target-certified local effects. The region and placement interfaces build on the [region composition plan](56-local-autosync-region-composition-plan.md) and [upstream integration plan](57-local-autosync-upstream-integration-plan.md).

The published host audit matched payloads and views on 57 of 66 Qwen leaves over 111 sampled executions. The four configurations below use the same model. Direct peer allocation certifies an endpoint plan without a whole-leaf exact certificate.

| Build | Exact | Conservative | Direct peer | Delegated | Host compile |
|---|---:|---:|---:|---:|---:|
| Prefill, may alias | 25 | 1 | 0 | 6 | 12.81 s |
| Prefill, separated | 25 | 3 | 2 | 2 | 12.82 s |
| Decode, may alias | 32 | 0 | 0 | 2 | 5.56 s |
| Decode, separated | 32 | 2 | 0 | 0 | 5.60 s |

## 1. Validate caller and storage evidence, then reduce guard evaluation

1. Exercise SPMD-to-Group forwarding through production RealizeSync. A wrapper that calls the Group twice, including once inside its return, must refuse forwarding. Preserve multiple returned SSA values and projections from the single dispatch result.
2. Pin the high-index boundary with a regression for a literal positive-step loop ending at INT64_MAX and one whose next induction update would overflow. FinalReaderBranch obtains its last index from LiteralIndexLoop, whose exclusive stop already bounds last + 1. An additional runtime check needs a reachable counterexample.
3. Make the access mode for omitted DDR geometry explicit when compact regions export crossing facts. Only a certified read-only projection can omit a possible write from the parent’s conflict check. Exercise read/read, read/write and unavailable-effect controls across adjacent children.
4. Trace executed commands and original guard operands in prefill out_proj_aiv and rms_recip. On the two audited executions per leaf, PyPTO and stock order the same producer completions. PyPTO evaluates 124 and 168 sync-only guards and executes 42 and 164 flag pairs respectively. Stock evaluates zero and executes 54 and 172 pairs. The first command difference in both kernels precedes payload zero. Stock initializes events and immediately consumes one, while PyPTO starts the payload without those commands. Try encoding the existing PyPTO commands by phase. Verify operands, payload order, literal event IDs, barriers and consumption at each visit, including skipped and empty visits. Evaluate any change in executed commands as a separate schedule.
5. In the experimental GEMM phase encoder, allow comparison through dominating, pure INDEX definitions with identical machine-width values at every use. Preserve scope, overflow and division semantics. Differential controls move a wait, rebind an index and introduce a memory-dependent coordinate. Measure each budget refusal independently, recording control nodes, payload copies and emitted text size before changing a budget.
6. Compare verified variants on 910B2 with paired blocks, a same-object control, loaded native hashes and numerical checks. Report dynamic guards, flag pairs, barriers, native text bytes and latency separately. Production policy changes require device evidence. Track partial-merge’s differing row-multiply workspace at byte 16,704 under Buffer lowering.

## 2. Compose recurring readers across regions

Trace the first PyPTO-only completion at fixed payloads and views in rope_kv_cache (24 relations on two workers) and swizzled-tail GEMM (7,800 across 20 workers). For each, recover the byte conflict, the earlier reader visit, the first consumer and the old wait that must consume an event before its next set. Locate the first decision that imposes the relation in demand analysis, composition or physical allocation.

Extend RegionCrossingQueries and the sequence composer incrementally to multiple adjacent regions and repeated children. Keep exact child fragments when a crossing requires an enclosure. Refuse reduction when reachability is unknown. Route applicable peer endpoints through the same composer while preserving authored cuts. Test regrouped sequences, rotating slots, first entry, backedges, short and skipped visits, overlapping-byte and scarce-ID controls, and a held-out loop nest. Compare both directions of the completion-relation difference and retain witnesses for necessary services.

## 3. Qualify caller alias and lifetime guarantees

Publish may-alias and contract-qualified counts separately. At baseline the compiler owns 26/32 prefill and 32/34 decode leaves under may-alias, and 30/32 and 34/34 under separated allocations. Six endpoints recover under separation. Trace the caller evidence for each external read/write pair, including LM head’s 2,432 PyPTO-only sampled relations under may-alias. Carry only separation proved by the caller or guaranteed by the invocation ABI. Read-only use through one formal still permits writes through another alias.

For the remaining partial-attention pair, establish both writer publication before the cached reader’s pickup and reader completion before the next overwrite of qkpv_order, or prove distinct live storage generations. Cache invalidation alone supplies no overwrite order. Keep the upstream model fixed. Record the first missing obligation when the runtime and program cannot establish one. Claim 66/66 only for a configuration whose contract, ownership manifest and downstream insertion audit all pass.

## 4. Consolidate physical binding

Inventory finite, finite-Vec, closed-prefix, structured and direct peer binding by the inputs each consumes. Migrate one class per change to a typed placement plan carrying issue/capture positions, guards, directional events, native reservations and consuming-wait lifetimes. Preserve public attribute and staged-IR compatibility. Start with the simplest remaining overlapping binder. Migrate the structured chain only once the common contract represents its loop-carried last-pipe state. Round-trip the plan and independently lower it, replay across branches and recurrence, and retire each superseded production path after equivalence is established. Record any order-adding scarcity repair separately.

## 5. Exercise the instruction contract on a new operation

Choose one upstream A2/A3 FIXPIPE form whose native implementation, dtype, layout, rounding and event claims can be pinned. Register its explicit and implicit accesses and physical byte footprints, and verify both exact and conservative examples through native emission with overlap and unsupported-mode controls. The generalization test is admission without changes to a demand solver. Track A5 credit-bank sharing separately against target evidence, retaining the existing endpoint resource contract until the sharing question is settled.

## Acceptance record

For each behavior-changing increment keep the source revision, compiler and model configuration, host tests, routes and first refusals, paired payload/view fingerprints, execution scenarios and compile time. Compare command tapes against the previous implementation for encoding changes and compare completion-to-issue relations against original obligations for scheduling changes. Report stock and Frontier results only where payloads and physical views match. Preserve the may-alias and disjoint Qwen audits and the two TileLang controls. Device claims require timings for the objects actually loaded.

### First Gate 1 increment

The new regression reproduces an SPMD wrapper executing its Group both in the body and inside the return. The baseline granted both endpoints ownership. RealizeSync now refuses that wrapper and accepts the single-dispatch control. Compact import now records read-only evidence for omitted storage. Sequence composition treats unknown omitted effects as conflicts with any adjacent access in that space. The high-index test accepts the last visit at INT64_MAX − 1 and rejects an overflowing induction update.

Host verification passed 240 focused Python tests and 12 CTest checks. Under both GM policies, prefill and decode reproduced the published C++, routes, ownership and insertion audits. Persistent and swizzled-tail GEMM reproduced their PTO and C++.

On the same placed functions, forcing the existing loop-phase experiment with the production growth budgets retained the original commands. Across the two sampled workers, out_proj_aiv still evaluated 124 guards and rms_recip 168. Both outer loops start at a worker-dependent value (stride 20 for projection and 8 for RMS), which the finite-Vec literal-frame check declines. RMS also has a 20-visit inner loop for which the encoder selected no varying phase. These refusals occur before charging the growth budget. The next encoding experiment should represent visits relative to a proved worker start, compare per-visit command scripts, and retain a counterexample with unequal worker trip counts. Any whole-loop transformation must also preserve nested payload order and carried values.

### Gate 2 host results for recurring readers and regional composition

A repeated region can export the reader of the requested bytes across adjacent loops whose accesses are proved disjoint. Regression cases place an overlapping reader in either neighboring loop. Both retain the conservative handoff. For a retained straight-line child followed by a guarded loop, the planner can publish the incoming prefix at an earlier cut for the first visit. It checks the skipped path and retains the ordinary transfer on the backedge. Event replay checks repeated tests of an immutable index bound under both outcomes. Native scratch and private signals can participate in the acknowledgment proof when the native signals occupy reserved IDs disjoint from all explicit commands.

In upstream prefill RoPE, the first slot-mapping load overwrites UB at byte 57,344. The preceding reciprocal reads those bytes. The subsequent two row/column multiplications can still run when the load starts. On recurrence the load waits for a conversion in the preceding visit which reads the same storage. With payloads and physical views fixed, the two published worker traces have 4 PyPTO-only completion relations against stock, down from 24. Stock has zero relations absent from the revised plan on these traces. The four remaining differences originate on MTE3. The first is a store at payload 470 ordered before the row multiply at payload 483 by the wait before payload 479.

| Per sampled worker | Previous | Revised | Stock |
|---|---:|---:|---:|
| Executed flag pairs | 478 | 478 | 481 |
| Executed barriers | 265 | 265 | 265 |
| Sync-only guard evaluations | 2 | 36 | 0 |

Across 40 additional worker/extent combinations (including zero and short loops), the revised plan preserved the required reader completion at all 451 slot-mapping loads. Replay counted 165 fewer completion relations against the previous plan, with zero added, identical executed flag and barrier counts, and zero unproved event republications. These host measurements leave device latency open.

The sequence composer accepts up to eight adjacent compact loops followed by a finite tail. All children use the same partition of placed bytes. Each merge retains the original issue and completion coordinates. Binding checks separately whether placing a prefix at a sibling's entry would also order unrelated work. If that happens, the audit retains the exact demands and identifies the binding refusal. A three-loop control checks a load and a later overlapping overwrite with an intervening disjoint loop. The mixed-endpoint control checks a pair of sibling loops under both outcomes of the final store guard.

The swizzled-tail GEMM reuses four Mat slots. The first loads of each slot pair occur on K visits 0 and 1. The final extracts that read them occur on visits 14 and 15. The old parent wait drained all MTE1 work at every tile boundary. The fused planner keeps that wait on first entry and extends each child's existing directional event from its last reader to the next visit's first overwrite. It uses the original placed accesses, the child's selected token graph, and the parent's caller-proved GM domains. A late parent read of the same Mat slot invalidates the proposal and retains the incumbent wait.

The recurring handoff requires a direct, unconditional retained child inside a qualified sequential parent. Memory replay checks first entry and two successive backedges against a placement that is uniform across outer visits. A separate consuming-event replay checks zero visits, one visit, and any number of middle visits before exit. It checks every explicit bank against native reservations and proves consumption before republication. Unsupported control or geometry, insufficient proof budgets and ambiguous payload identity retain the incumbent. Lowering a public staged token program preserves its explicit parent wait. The fused pass can use the original unsynchronized program to justify the weaker order.

Across all 20 workers, native C++ replay removed 5,400 extract-to-load and 2,400 matmul-accumulate-to-load relations relative to the previous emission, with zero relations added. A differential byte oracle found no overlapping conflict among the 7,800 removed relations. All consuming events were balanced. Relative to stock, the revised plan imposed 1,200 relations that stock omitted, while stock imposed 162,080 relations that PyPTO omitted. The revised plan executed 62,340 flag pairs compared with 61,440 previously and 67,400 under stock.

The planner also compares the candidate and incumbent completion ranks at every original payload. A proposal must reduce at least one frontier and add no completion to any frontier in the replay. With may-alias GM, the existing FIX → MTE2 entry already relays the reader completions on the full-width and tail swizzled GEMMs. Both keep their original handoff. All 20 workers of the full-width control produced identical payload and event order. The separated tail case passed the strict improvement check. Its analysis route remains conservative with a retained compact child.

The first encoding introduced separate conditional flags at the certified cuts. A bounded rewrite now opens the matching guard at an existing command site when all concrete child coordinates yield the same commands in the same order. It also checks branch-local scalar definitions and their values. In the separated tail case this reuses all eight existing SET and WAIT sites. Across the 20 workers, sync-only guard evaluations were 356,800 previously, 432,640 with separate guards, and 360,720 with the verified encoding. Generated C++ grew from 18,360 to 18,888 bytes. Device latency and native object size remain unmeasured.

The compiler-generated separate-guard and folded versions produced the same 197,020 payload and command entries across all 20 workers, including event IDs. Persistent GEMM retained byte-identical PTO and C++. All four unchanged-upstream Qwen builds preserved ownership, analysis routes and downstream insertion audits across 29 prefill and 33 decode units. Only prefill RoPE changed native C++ source relative to the published baseline. Ownership under may-alias/separated allocations was 26/32 and 30/32 for prefill, 32/34 and 34/34 for decode. Host qualification times were 15.31/19.33 s for prefill and 10.88/10.96 s for decode. Gate 2 passed 553 Python regressions, 12 CTest checks and function attribute parity.

## Gate 3 results

The caller may now attach `gm_disjoint_pairs` to an external orchestration entry. Each pair identifies two tensor formals whose storage is disjoint throughout this invocation. The compiler follows actual arguments, views and wrappers to that entry and checks every caller. A cached read can use separation from a particular writer. Giving a leaf formal its own conflict domain requires separation from every participating tensor. An alias with the same known backing storage defeats both proofs. Public staged lowering rechecks the premises against the supplied program.

The qualification harness accepts `--gm-alias-policy selective --gm-contract FILE`. The UTF-8 JSON object contains the specialized entry name (`entry`), pairs of tensor parameter names (`separate`), and a nonempty description of the caller guarantee (`provenance`). It resolves the names before lowering, keeps the global disjoint switch off and records the contract bytes and hash. Only invocations satisfying that ABI can use the resulting artifact.

| External GM contract | Prefill owned leaves | Decode owned leaves |
|---|---:|---:|
| May alias | 26/32 | 32/34 |
| Selective pairs below | 30/32 | 34/34 |
| All distinct external allocations separated | 30/32 | 34/34 |

These host compilations used unchanged `pypto-lib` at `182990263`, 40 layers, batch 1 and prefill length 256. Selective and blanket separation produced identical kernel C++ across 29 prefill and 33 decode units. Recompiling all units with downstream insertion disabled produced identical C++ for the 28 owned prefill units and all 33 decode units. The delegated partial-attention unit used downstream insertion.

- **Prefill attention.** The AIC reads `block_table`. The selective caller separates it individually from `k_cache`, `v_cache` and `out`. Removing each pair in turn from the placed program exposes a writer in RoPE or LM head. Both single-block mixed units recover ownership.
- **Decode attention.** The AIC reads views of `seq_lens` and `block_table`. The selective caller separates each of those two roots from `k_cache`, `v_cache`, `out`, `sampled_ids_out` and `next_hidden`. Removing each pair exposes a write in attention, LM head, greedy sampling or token embedding. The compiler checks these possible writers across dispatches.
- **LM head.** Both entries additionally separate `out` from `lm_head_weight`. The other loaded tensor comes from a fresh allocation. Without that guarantee, an output store on FIX can conflict with the next weight load on MTE2. Across workers 0 and 23 in each model, emitted-C++ replay found 2,432 completion-to-issue relations present only in PyPTO compared with stock. The selective plan reduced those to zero. Stock still imposed 19,706 relations absent from the selectively qualified plan in each model.
- **Partial prefill attention.** `qkpv_plan` writes a 512-byte `qkpv_order` allocation reused across the block loop. The first reported refusal identifies that allocation on both sides and fails to prove GM publication before cached reader pickup. The writer allows early resolution and the AIC invalidates its cache at pickup. A second obligation is independently decisive on a recurring visit. The mixed reader receives the order table as an input. Pinned TensorMap runtime `c98d6a64b` tracks modifiers, and the next planner submission has no explicit dependency on that reader or its merge. An external ABI guarantee cannot supply reader completion before the next overwrite of the same allocation. Both endpoints remain delegated.

Four additional full-model control builds isolated the two uses of the contract. Supplying only the LM-head pair changed exactly `lm_head.cpp` in each model and preserved the may-alias ownership counts. Supplying only the attention pairs recovered the six attention endpoints and kept the may-alias LM-head kernel. The host gate passed 297 focused Python tests, 12 CTest checks and function attribute parity. Device latency and numerics were outside this qualification.

### Gate 4 physical binding

Staged `InsertSync` and fused `RealizeSync` use the same decoder for the analysis tag on a logical function. Public IR retains its existing attribute names and values. The tag identifies a candidate binder. The binder checks the token graph, invocation evidence and target resources before emitting physical commands.

| Input to binding | Representation and verification |
|---|---|
| Straight-line finite tokens | The flat placement records original statement cuts, directional IDs and barriers. Rebinding checks the original token inventory and resource claims. |
| Finite-Vec activation traces | Each concrete trace binds through the finite binder. The visit-script encoder reconstructs guards over the original visits. |
| Closed prefixes and reader exports | Ordinary prefixes retain their command tape. Regional and retained readers share an adapter which takes publication and consumption cuts from token SSA. Saved reader choices are checked against those cuts, the available IDs, and the required return handoff. |
| Flat periodic families, including finite mixed endpoints | A handoff records the first producer and consumer occurrences, visit count, direction and rotating IDs. The verifier checks each lane's recurrence and consumption before the next publication on a shared ID, including native and boundary reservations. The emitter and the peer boundary check consume the same placements. |
| Structured and scoped plans | The structured-chain binder carries the previous issuing pipe through branches and loops. The scoped binder retains its domains and guard-dependent ID assignments. These inputs continue to use their respective verifiers. |

The resource verifier also walks nested regions and value expressions. A physical command at a statement cut must have a target-legal pipe and literal operands. Using that same command as a guard or yielded value fails verification, including when the IR shares the call node with a valid statement.

On unchanged upstream Qwen at `182990263`, all 29 prefill and 33 decode compilation units reproduced the Gate 3 PTO and PTOAS C++ byte for byte under each of the three GM contracts. Route assignments, ownership and downstream insertion audits matched for every unit. The six compiles took 19.35–19.46 seconds for prefill and 8.22–8.30 seconds for decode on this single-worker host run. TileLang persistent GEMM and swizzled-tail GEMM also reproduced both outputs from the accepted recurring-reader implementation. These comparisons fix the device command schedule and guard code for the tested configurations.

Host acceptance passed 526 Python regression tests, 12 CTest suites and parity for 38 function attributes. The archive controls check a legal alternate ID through emission and reject a shifted capture, premature republication, a reserved ID and a foreign target. Skipped and recurring reader visits were replayed against the original commands.

### Gate 5 local FIXPIPE operation

A2/A3 AIC can now lower an unscaled `tile.assemble(..., pre_relu=True)` from FP32 Acc to BF16 Mat. The FIX pipe reads the Acc window, applies ReLU and narrows to BF16, and writes the corresponding Mat boxes. In the pinned implementation this is a single transfer with the default accumulator store phase and no scale operand, scratch buffer or numbered event. The compact importer and the conservative path use the existing matrix-insert effects and a shared placement check. [PTO-ISA implementation](https://github.com/hw-native-sys/pto-isa/blob/01439aa71c1affc1751d60efa55324978bcfc533/include/pto/npu/a2a3/TInsert.hpp) · [Buffer lowering contract](../passes/58-lower_tile_to_buffer.md)

Host replay covered a preceding MTE1 reader of the destination, on overlapping and disjoint boxes, followed by a complete reload. Both routes preserved every required completion and balanced their events. A separate frontend test used exact-only AutoSync and conservative prefix lowering on the same placed input. PTOAS emitted `ReluPreMode::NormalRelu` with automatic insertion disabled for both. The CPU reference checked negative values, both BF16 tie directions, and preservation of the neighboring 16-column block. A complete write may target a distinct result allocation. A partial write requires the original target in place. Empty source extents and an unaligned explicit address fail qualification. Device execution was outside this host run. [Frontend and native controls](../../../../tests/ut/ir/transforms/test_lower_buffer_matrix.py) · [Byte and event replay](../../../../tests/ut/ir/transforms/test_conservative_sync_storage.py)

The A5 catalog continues to describe authored buffer credits per endpoint. The published lock semantics and mixed-unit code generation leave simultaneous equal-ID contention across AIC and AIV unresolved. [A5 evidence and scope](../backend/01-sync_resources.md)

The host gate passed 1,709 Python tests, with two expected failures, all 12 CTest checks and parity for 38 function attributes. Four TF32 test variants now check the actual Buffer matmul attributes directly, so their result is independent of printer spelling. Across all three GM contracts, the 29 Qwen prefill units and 33 decode units matched the Gate 4 PTO and C++ byte for byte, along with every route, ownership and downstream insertion audit. May-alias ownership was 26/32 prefill and 32/34 decode. Selective and blanket separation both gave 30/32 and 34/34. Host qualification took 14.1–16.8 seconds for prefill and 6.3–7.1 seconds for decode while another single-worker test run was active. The persistent GEMM retained its exact route and the swizzled-tail GEMM its regional prefix route. Both matched Gate 4 in PTO and C++.
