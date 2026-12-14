# Qwen ownership under may-alias

**Target.** Compile all 32 prefill and 34 decode leaves through PyPTO Local AutoSync on A2/A3 TensorMap with `--gm-alias-policy may-alias`, `autosync_disjoint_gm=False`, and no supplied `gm_disjoint_pairs`. A conservative local plan qualifies. The entry must support legal overlapping arguments with the values and ordering promised by the program. A mode that rejects overlap or delegates the overlap case to PTOAS is a partial result.

## Starting point

Pin compiler `a3fa7c4cf`, the qualification library `182990263e` with the recorded decode ABI patch, PTOAS v0.80, 40 layers, batch 1, prefill length 256, scalar GM DMA enabled, and `conservative_prefix`. Preserve the supplied tool, input, model and patch hashes. Compare both the generated orchestration and the final per-unit PTOAS flags. [Baseline and ABI patch](../../../../tests/benchmarks/prefill_sync/upstream61) · [Qualification driver](../../../../tests/ut/ir/transforms/qualify_qwen_whole_model.py)

| Entry | May-alias / selective ownership | Missing units and first reported obligation |
|---|---|---|
| Prefill | 26/32 · 32/32 | Both endpoints of each of `qk_pv_partial_plan`, `qk_pv_single_block` and `qk_pv_single_block_0`. All six local plans verified. A possible overlap between `block_table` and LM head’s `out` requires the reader to finish before overwrite. |
| Decode | 32/34 · 34/34 | Both endpoints of `attn_swpipe`. The authored-GM check runs before local planning. For `seq_lens` overlapping `k_cache`, an earlier writer must publish before a later cached reader’s task pickup. The reported writer allows early resolve. |

The existing selective prefill contract also covers K/V-cache writers. Decode has further metadata/writer pairs. The first refusal and the selective pair list are starting evidence, not an exhaustive list of necessary repairs. Keep the existing private `qkpv_order` proof and use `rope_kv_cache` as an owned conservative control. [Invocation checks](../../../../src/ir/transforms/utils/sync_gm_invocation.cpp) · [Mixed-unit ownership](../../../../src/ir/transforms/utils/peer_fifo_pair.cpp)

## Gate 1 — Establish the obligations and the expected values

Add an opt-in diagnostic walk alongside `CachedReadRefusal` and `StableAcrossDispatches`. Reuse the production write summaries and task queries. Preserve the normal first-refusal path and its proof budget. For each candidate conflict record entry formals, actual views and byte ranges (or unknown bounds), reader/writer occurrence and branch or loop context, direction, required completion or publication, first unproved step, and whether a budget stopped the search. Deduplicate equivalent witnesses; label incomplete inventories. Check overlapping endpoints **within the same mixed dispatch** separately from different visits of the same launch site.

For each endpoint and relay, record the concrete submission, its early-resolve setting, whether the runtime tracks each participating argument (including manual tracking opt-outs), and whether each edge is explicit or automatic. Keep unknown fields explicit. A tracked descriptor or an early-resolve bit by itself does not prove the edge or its strength.

For each remaining overlap establish which value the source and runtime contract entitle the reader to observe. Use distinguishable old/new, valid metadata values and a small reference execution. Record whether the reader needs the entry value, a preceding write, or whether order is unspecified. Trace the emitted dependency or storage lifetime through wrappers and generated orchestration. Submission order, an input annotation, and distinct tensor descriptors alone cannot discharge a conflict.

**Accept** a reproducible inventory covering all four units, with unknowns explicit and 58/66 and 66/66 reproduced in the two baseline modes. Classify each witness as already ordered, proved disjoint under may-alias, proof limitation, missing runtime edge, or unresolved semantics. An unresolved value contract blocks a semantic rewrite for that case.

### Gate 1 host results

The 40-layer qualification reproduced 26/32 prefill and 32/34 decode leaves under uncontracted may-alias, and 32/32 and 34/34 under selective disjointness. In all four compilations the emitted kernels, orchestration and per-unit PTOAS insertion audit matched the pinned comparator. The optional diagnostic uses a separate copy of the invocation evidence after managed-table preparation. Each distinct task-order query gets its own budget in that copy. [Qualification receipt](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/gate1.json)

| Mixed group | Submission sites | Proved disjoint | Order obligation discharged | Inter-task proof unresolved | Same-dispatch overlap unresolved |
|---|---:|---:|---:|---:|---:|
| Prefill `qk_pv_partial_plan` | 4 | 1,704 | 12 | 36 | 0 |
| Prefill `qk_pv_single_block` | 1 | 209 | 1 | 9 | 0 |
| Prefill `qk_pv_single_block_0` | 1 | 209 | 1 | 9 | 0 |
| Decode `attn_swpipe` | 1 | 226 | 0 | 20 | 4 |

A row counts directed obligations over static occurrences, operands and native write effects. Repeated sites can contribute both directions. A successful query can mean that the two visits never co-execute in that order. All 20 additional comparisons against synchronous prefill fence writes proved disjoint. Neither inventory exhausted a query budget or found an unclassified write origin. Actual descriptors and cached-load indices are recorded. Runtime-relative base addresses and the intersection of dynamically indexed accesses remain unknown. [Prefill inventory](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/prefill.json.gz) · [Decode inventory](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/decode.json.gz)

| Reader storage and writer | What the inventory establishes |
|---|---|
| Prefill private `qkpv_order` and `qkpv_plan` | Across four outlined sites, all four publication and four overwrite checks pass. An overlapping read of an initialized work item consumes that chunk's published plan. The prepared producer has early resolve disabled. |
| Prefill `block_table` and LM-head `out` | Six reader-before-overwrite checks return “no authored dependency from the earlier task occurrence.” The other six directions are vacuous because LM head is submitted after the windows. The page lookup requires the pre-overwrite value if this final store overlaps it. |
| Prefill `block_table` and RoPE K/V cache | Both directions remain unproved at six reader sites against two RoPE sites and two written formals (48 checks). The `rope_ready_deps` input is visible at the attention submission. Its presence alone does not cover every repeated reader/writer visit. Which metadata value is promised across a genuinely overlapping cache update remains unresolved. |
| Decode `seq_lens` and `block_table` against K/V cache, `out`, `sampled_ids_out`, `next_hidden` | Both visit directions for ten formal pairs stop at “unsupported parallel task-ID collection.” These twenty queries do not establish a missing runtime edge. For the four metadata/cache pairs the AIC cached load and the AIV store also share the same mixed launch. Each same-launch value contract remains unresolved. |

**Emitted orchestration.** In prefill the final single/group save sites (23/47) update the hidden state. Site 48 reads it and produces `final_normed`. Site 49 reads that descriptor and writes external `out` without an explicit attention task ID. Sites 48 and 49 both allow early resolve. This identifies the final candidate automatic hops for Gate 2. The transitive guarantee from each attention reader through every relevant join is still unproved. In decode, site 11 supplies seven predecessor slots, sets sync-start and early resolve, and submits one mixed task. Both its AIC metadata reads and AIV cache stores belong to that task. The recorded IR includes explicit dependency operands, relay tasks, branch paths, argument directions and per-argument tracking opt-outs. An automatic-predecessor field records eligibility for the current direct-edge proof. Transitive paths that the prover cannot reconstruct remain unknown.

**Value control.** A host reference uses two valid pages and two valid lengths in shared backing storage. With initial page 0 and length 1 it selects value 11. A four-byte overwrite of the page changes the result to 21, overwriting the length changes it to 12, and writing the adjacent word preserves 11. Reading a private entry copy gives 11 in all three cases. A snapshot therefore changes observable results whenever a later published value is required. The Qwen model reads lengths and page IDs through input descriptors, but this alone supplies no snapshot guarantee for concurrent K/V writes. Gate 1 leaves that contract open. [Host reference and task-order controls](../../../../tests/ut/ir/transforms/test_ordinary_cached_gm_read.py)

**Replay.** Run the existing whole-model qualifier with the pinned library/patch and flags in the receipt. On may-alias add `--audit-cached-gm` once for each mixed group in the table. It writes `cached-gm-inventory.json` next to the ordinary qualification receipt. Within each entry, join witnesses to submissions by `reader` and `writer` ID, then to arguments by submission ID and formal index. The compressed files preserve the full diagnostic JSON.

## Gate 2 — Prefill: prove the existing task chain first

Trace each dynamic attention reader through both taken and bypassed paths to every conflicting writer. For LM head, start at the final `spmd_submit`: it consumes `final_normed` and has no explicit dependency on the attention readers. Trace backwards through final RMSNorm, the producer of its hidden state, and the layer/window joins. Count an automatically tracked edge only where the selected runtime actually enforces it for the emitted arguments, scope and early-resolve mode. Preserve evidence across a join only when every path that performed the read covers its completion. Use the existing occurrence prover and retain the separate writer-to-pickup query wherever both visit orders are possible. [Task occurrence prover](../../../../src/ir/transforms/utils/sync_task_occurrence.cpp)

The current automatic predecessor test covers a single identical actual descriptor and is disabled for the reader-to-later-writer query. Audit the proposed attention → MLP → saved hidden state → final RMSNorm → LM head chain as a candidate. For each hop establish that the emitted runtime edge exists and identify what it orders: execution or pickup. For the overwrite, require completion of every preceding reader before the writer executes. Add mixed explicit/automatic relay controls, including an early-resolving relay, a tracking opt-out, and a removed dependency.

**Accept** each recovered pair with a small test using overlapping bytes and a negative control that drops the last reader from the join. Include an empty/skipped window and a second visit. Requalify all three mixed units after each proof change and report remaining witnesses. Proof-only changes must preserve orchestration and the already-owned leaf code. A missing edge advances to Gate 4.

### Gate 2 host results

The occurrence proof now discharges both order queries when the sites lie in opposite arms of the same branch and its condition depends only on immutable CHIP entry values. In prefill, `BATCH_DYN` comes from the entry descriptor. Every window selects the same single-batch or grouped arm. No execution contains an attention reader from one arm and a RoPE writer from the other. This accounts for all 24 newly discharged checks, including executions with repeated windows.

For co-executing tasks the prover can now follow an explicit dependency into or out of a TensorMap modifier edge. It credits a directly bound, nonempty private descriptor registered by a tracked INOUT or OUTPUT_EXISTING submission and looked up by a tracked INPUT or INOUT submission. It retains one registration per execution path, discards it at intervening submissions and opaque calls, and excludes parallel collections from this inference. Early-resolve credit suffices for execution order. A cached read still needs GM publication before pickup. The host controls pass the same tensor to the reader and writer and exercise tracking opt-out, early resolve, missing relay dependencies, and a join that drops the last reader. [TensorMap registration and lookup](../../../../runtime/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/dep_compute.h) · [Host regressions](../../../../tests/ut/ir/transforms/test_ordinary_cached_gm_read.py)

| Prefill conflict | Gate 1 unproved | Gate 2 unproved | Remaining proof |
|---|---:|---:|---|
| Opposite-arm RoPE K/V | 24 | 0 | The task visits are mutually exclusive. |
| Same-arm RoPE K/V | 24 | 24 | Both directions across visits for each of six readers and two cache operands. The manual RoPE submission takes the indexed `kv_tail[layer * 16 + b]` and the current `rope_ready_deps[0]`. A dependency for one layer and row does not establish order for arbitrary overlapping external storage in another visit. |
| LM-head overwrite | 6 | 6 | All six attention readers still need completion before `out` is written. |

On an active window the generated orchestration runs attention, the output projection and post-RMSNorm, then joins the post-norm IDs. The down-projection chains supply up to four task IDs to the MLP output cast (sites 22/46). The cast registers its row view of `window_done` as INOUT. Before saving the last token, a guarded CHIP `get_tensor_data` waits for the registered modifiers overlapping the full `window_done` descriptor. This is a candidate completion edge for an attention reader only after proving that its path reaches such a cast, its row view is nonempty, and the window executes the fence. The new direct-descriptor rule cannot certify those conditional slice and join obligations. The final save writes `final_hidden`, final RMSNorm reads that tensor and writes `final_normed`, and LM head reads `final_normed`. Both final submissions allow early resolve. Their tracking alone cannot establish completion of every earlier reader. The remaining 30 checks are unproved; none has a demonstrated missing runtime dependency. [Runtime scalar wait](../../../../runtime/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/runtime_core.cpp)

All four 40-layer host builds reproduced the Gate 1 kernel and orchestration hashes, downstream insertion flags and ownership. May-alias owns 26/32 prefill and 32/34 decode leaves. Selective disjointness owns 32/32 and 34/34. Both inventories completed without a budget refusal. The receipt lists the affected submission IDs, writer operands and directions for replay with the Gate 1 command. [Gate 2 qualification receipt](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/gate2.json)

## Gate 3 — Decode: qualify carried task IDs and cached pickup

First localize the refusing loop. The emitted IR contains `parallel(0, 16, 16, init_values=(cur, prev_out_tid))` with a carried one-element task-ID array. For a proved zero-trip loop, forward the incoming bindings. For a proved one-trip loop, bind the actual induction value, execute the body once in its scope, and map yielded bindings to results. For genuine multi-iteration parallelism, use the existing distinct-slot collection proof where applicable. Extend it only for a witnessed case with a provable writer per slot and a join consuming all required IDs. Colliding slots, missing readers, or unknown visits must retain an explicit refusal. [Existing collection and alias tests](../../../../tests/ut/ir/transforms/test_ordinary_cached_gm_read.py)

Recovering a task ID identifies the predecessor; it does not upgrade execution order to publication before pickup. An early-resolving writer can still qualify through a separately verified relay that delays pickup until after publication. If no such path exists, take the witness to Gate 4. Evaluate disabling early resolve at the relevant submission or a target-qualified uncached read only when the required value and ordinary write/read ordering are also proved.

**Accept** positive and negative 0/1/many-trip tests and rerun the decode inventory. For each recovered cached read show actual GM publication before reader **pickup**, including repeated layers. A dependency effective only before execution is too late for pickup-time cache invalidation. Check the AIV store and AIC read in the same dispatch where their ranges can overlap; a dependency between dispatches cannot order those endpoints. Record any remaining obligation for Gate 4. Gates 2 and 3 can proceed independently after Gate 1.

### Gate 3 host results

The first decode loop carries `prev_out_tid[1]` through `parallel(0, 16, 16)`. Its only visit uses IV 0, replaces slot 0 with the copy task ID and forwards the array to the next submission. Fixing this loop alone left all 20 inter-task queries at a later parallel collection. The emitted output projection also fills 26 slots of a 50-element array. Down projection fills 85 slots as `row * 17 + column`, with five parallel rows and 17 sequential columns.

The occurrence prover forwards the initializer on zero visits and evaluates the scoped yield on one visit. For multiple visits it follows the emitted in-place array backing, proves unique writers per slot and checks the dependencies the consumer actually reads. It rejects array replacement, competing writers, and a compiler-derived fan-in that changes the backing. The bounded array replay handles up to 128 slots. Work and path-state budgets still apply. [Occurrence proof](../../../../src/ir/transforms/utils/sync_task_occurrence.cpp) · [Overlap, missing-reader and early-pickup tests](../../../../tests/ut/ir/transforms/test_ordinary_cached_gm_read.py)

| Decode obligations under may-alias | Gate 2 | Gate 3 |
|---|---:|---:|
| Storage proved disjoint | 226 | 226 |
| Visit order cannot occur | 0 | 4 |
| Inter-task order unproved | 20 | 16 |
| Same-dispatch overlap unresolved | 4 | 4 |

The four discharged queries cover both metadata inputs. Token embedding writes `next_hidden` before any attention submission, so an attention visit cannot be the earlier submission in that pair. Greedy sampling writes `sampled_ids_out` after all attention submissions, so it cannot be the earlier writer in a publication-before-pickup query. Each reverse direction still needs a completion edge. No cached load acquired a new publication guarantee.

**Gate 4 handoff.** The first production refusal now identifies the AIV store to `k_cache` and a later AIC cached load from `seq_lens`. The mixed attention task allows early resolve. Its seven predecessor slots establish neither an all-layer publication proof nor an order between its own AIC read and AIV store. The four same-dispatch cases pair `seq_lens` or `block_table` with K or V. Establish the required metadata value under genuine overlap before selecting a repair. The sixteen inter-task refusals report unavailable order evidence; none stopped on the collection shape or proof budget.

All four pinned 40-layer builds reproduced Gate 2 kernel C++, orchestration and per-unit PTOAS insertion flags. May-alias owns 26/32 prefill and 32/34 decode leaves. Selective disjointness owns all 66. [Gate 3 qualification receipt](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/gate3.json)

## Gate 4 — Repair demonstrated gaps in orchestration

Choose the smallest repair justified by the required value. For an old value whose last readers precede a later overwrite, carry and join the actual outstanding reader IDs at that writer. A skipped branch preserves prior outstanding readers. For a required newly written value, establish publication and a runtime-supported dependency that delays cached pickup. For metadata required to keep its entry value through an overwrite, a private snapshot is a candidate: establish copy completion before any clobber, order its consumers, prove freshness and lifetime, and redirect only the qualifying reads and derived views. A snapshot would be incorrect for a consumer entitled to a later write. If alias semantics are undefined or the intended value is ambiguous, document the limitation and obtain a contract decision.

Build a candidate rewrite on a copy, recompute invocation evidence, and recheck both directions plus the existing mixed-unit protocol before publishing. Use the managed-table rewrite as precedent for re-verification. When a repair would serialize or copy on common disjoint calls, evaluate a runtime byte-range test selecting a fast path and a fully PyPTO-owned overlap path. Keep the rewrite generic over effects and occurrences. Measure added dependencies, copied bytes, scratch lifetime and compile time. [Managed storage preparation](../../../../src/ir/transforms/utils/sync_managed_table.cpp) · [Managed-table negative controls](../../../../tests/ut/ir/transforms/test_partial_attention_table_lifetime.py)

**Accept** an actually overlapping execution for each repair, the disjoint control, and a mutation removing just the required edge or copy. Check old/new values, cache-visible order, skipped and repeated visits, and rollback of the complete mixed unit on failure. A same-dispatch conflict that needs a new cross-core protocol is a design checkpoint; do not count the unit as recovered until a verified repair exists.

### Gate 4 host investigation — which metadata value?

In the pinned decode component, AIV reads `seq_lens` for RoPE and appends K/V. Both cores then execute whole-GM cache invalidation, a GM fence, a mixed rendezvous and another invalidation. AIC reads the sequence length and page IDs **after** that cut. This sequence survives Buffer IR and PTOAS emission (`attn_swpipe.pto` lines 61–64 and 1285–1288 in the Gate 3 may-alias build). The same-dispatch diagnosis therefore has an existing candidate publication boundary. Proving its byte coverage and visibility would address post-append reads only. It would establish neither an entry snapshot nor ordering among Phase 0 workers or across layers.

The pinned component golden (`test_paged_attention_pypto.py::golden_attention`) converts the page table to int64 before appending and uses the fixture's lengths for attention. The prefill golden clones K/V and copies the results back after its page lookups. The model contract gives the metadata input direction and the caches in/out direction. It supplies no explicit rule for metadata bytes overwritten through another formal.

A CPU probe at library `182990263e` runs the actual component golden with four bytes of a real BF16 append row backing an int32 input. Old and new page IDs and lengths are valid. With zero query, one output channel is the exact mean of the selected rows. Each row below ran against K and V independently. The length control uses a BF16 subnormal bit pattern on the host. [Reproducible probe](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/overlap_probe.py)

| Input placement | Component golden | Lookup using live bytes after append |
|---|---:|---:|
| Separate backing (four controls) | 12 | 12 |
| Overlapping page ID, 1 → 0 | 12 | 10 |
| Overlapping sequence length, 2 → 1 | 12 | 20 |

Run the probe with the compiler's Python environment and the qualification library root and `models/qwen3_14b` on `PYTHONPATH`. These eight host results distinguish the two contracts. Device behavior under overlap and a full-entry guarantee across layers are unverified. Qwen adopts entry-value semantics for `seq_lens` and `block_table` across every layer and window. Cache and output writes reach caller storage. The entry must opt in explicitly for each metadata formal. The compiler will materialize an unconditional private copy before the first possible clobber and recheck invocation evidence. Unannotated inputs retain their ordinary semantics. Gate 5 measures the unconditional copy first.

### Gate 4 host implementation and qualification

The CHIP entry declares `pl.func_attr({"entry_value_params": "seq_lens block_table"})`. The frontend checks that each named parameter is a packed rank-one int32 input used read-only, including across calls. It allocates fresh invocation-scoped tensors and copies their elements with synchronous TensorMap scalar reads and writes before submitting work. All original uses of the metadata use those private descriptors. K/V and output parameters retain their caller descriptors. The unconditional cost is one int32 read and write per element plus two private allocations. The pinned prefill inputs copy 12 logical bytes and decode copies 132, before allocator overhead. [Model patch](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/qwen-entry-values.patch) · [Compiler preparation](../../../../python/pypto/ir/_entry_values.py)

AutoSync checks the prepared IR through its ordinary invocation proof. For a synchronous CHIP initializer, the write and the dispatch must resolve to the same unique fresh storage and the entire initializing statement must finish before the dispatch's enclosing statement starts. A synchronous overwrite after submission fails this proof. The scalar-address proof checks the actual allocation size against an immutable entry descriptor dimension. Host overlap tests execute the prepared IR for zero, one and three reader visits with exact overlap, shifted overlap, disjoint slices and independent allocations. Removing the opt-in exposes the later overwrite in both overlapping controls. [Overlap tests](../../../../tests/ut/ir/transforms/test_entry_values.py)

Both 40-layer entries passed the strict may-alias qualifier with no disjoint pairs. Prefill recovered six endpoints (four conservative, two direct peer) and owns 32/32. Decode recovered both conservative attention endpoints and owns 34/34. The four recovered modules disable downstream insertion. All 29 prefill and 33 decode modules produced identical kernel C++ when downstream insertion was explicitly disabled. Device overlap correctness, allocator cost and entry latency remain Gate 5 measurements. Apply the model patch to the pinned qualification library with the existing decode ABI patch before reproducing these results. [Host qualification receipt](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/gate4.json)

## Gate 5 — Demonstrate 66/66 and price the repair

1. Run the pinned host qualifier on both entries with may-alias and `--require-pypto`. Require 32/32 and 34/34, a verified local planner for each formerly delegated endpoint, atomic group ownership, and downstream sync insertion disabled in all owned units. Keep the selective ABI as a 66/66 comparator. Report new ownership and exact/conservative local planning separately.
2. Independently replay small task graphs against physical byte overlap and runtime cache rules. Exercise separate allocations, exact overlap, partial overlap, same allocation with disjoint slices, both submit orders and repeated visits. Retain a held-out orchestration using the same operations under different loop/branch structure. Compare affected leaf and orchestration diffs to baseline and explain each new edge or copy.
3. Send a paired 910B2 task after host qualification. Verify actual device address ranges survive staging. Run valid overlapping inputs with distinguishable metadata, check the affected outputs and cache state against the value reference, and check full-depth ordinary Qwen on disjoint inputs. Compare entry latency and throughput against the pinned baseline on inputs supported by both arms; record separate overlap-path cost, workspace and noise controls. Report host ownership, device correctness and performance as separate outcomes.
