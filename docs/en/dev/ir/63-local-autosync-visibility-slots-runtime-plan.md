# Local AutoSync after the 6c8f4bed0 rebase

**Status** — Item 1 landed in `ce42ec999` on `6c8f4bed0`. Merge `0859bda95` integrated #3876 and #3886 through `5f58e1073`. Items 2–4 have host implementations and regression coverage. The sections below retain the design and acceptance criteria.

## Host results

- **Emitter.** On the rotating Buffer copy, PYPTO, DSA_RP and PTOAS planners produced identical PTO and C++ before and after the merge. Compared with a separate build of `5f58e1073` with AutoSync off, the fork already reused one modulo expression. The only C++ differences were SSA numbers in comments. Reuse tests cover failure recovery, raw workspace identity and physical subview ancestry through reshape.
- **Scalar visibility.** Discovery and qualified operations share the cached operand identity. Native effect discovery indexes formal positions and written bases. Caller separation, publication before pickup and retirement before overwrite remain independent obligations. The entry replay covered 123,288 schedules across 24 cases with zero snapshot errors and 51,660 live-value mismatches.
- **Slots.** Bounded direct IVs previously failed exact import for 2, 3 and 16 slots. The resolver now joins the per-use native proof with the range at the original cut. Both the shared and standalone import paths consume this evidence. Peer slot resolution remains unchanged. Nested tests retain the outer slot frame across sibling loops, including a skipped sibling. The measured import counters agree at 65 and 1,025 inner visits.
- **Native vector reads.** A 256-byte FP32 comparison repeat on a 128-byte row reaches the next slot. The conservative planner now publishes the completion flag after the comparison and waits before loading the adjacent slot. Both direct and modulo selectors reject a final repeat that exceeds usable UB, even when the two logical rows fit.
- **Runtime.** The host checks cover reordered Call and Submit outputs after workspace injection, computed task IDs, recorded Graphs, launch hints, A5 resident ownership and Tile-only exclusions. The independent C-pointer provider passed the hidden-writeback and generated-cache tests. CANNBotDSL was unavailable. A5 device reload and device performance remain unverified.
- **Qwen.** The four runs preserved the ownership table below, cached GM inventories, all 132 kernel files and four orchestration files. The refusal comparison ignores changed line numbers in `sync_gm_invocation.cpp`. Both strict snapshot replays passed, including removal of each required copy.

### Slot replay

The direct selector and explicit modulo gave identical results on each row. The fixture in `test_slot_sync_import.py` has one load, one vector operation and one store per visit. Each cost tuple lists executed flag pairs, barriers, conditional evaluations and excess completion-to-issue relations, in that order. The required relation is the transitive closure of original pipe order and byte hazards, restricted to payload completions and issues. Every replay covered it and consumed all events.

| Slots | Visits | Start, step | Required | Ordinary selection | Forced conservative |
| --- | --- | --- | --- | --- | --- |
| 2 | 2 | 0, 1 | 9 | exact (4, 1, 4, 0) | (11, 6, 6, 3) |
| 3 | 3 | 0, 1 | 18 | exact (6, 1, 10, 0) | (15, 9, 0, 18) |
| 16 | 7 | 2, 2 | 84 | exact (14, 1, 54, 0) | (35, 21, 0, 126) |
| 16 | 1 | 5, 2 | 3 | exact (2, 1, 0, 0) | (3, 0, 0, 0) |
| 16 | 16 | 0, 1 | 408 | regional prefixes (64, 1, 0, 646) | (80, 48, 0, 720) |

The current exact binder requests 16 MTE2→V lanes on the last row, with eight eligible IDs. This is a limit of the chosen binding. The replay does not prove that 16 IDs are necessary. The ordinary policy retains ownership with additional ordering.

## Baseline and decision rules

The rebase brought in 30 commits from `95a44cf35..6c8f4bed0`. The compatibility work in `514c18b19` already adapted workspace projections, slot tracking and VF emission. Item 1 then shared `OrchestrationReturnMap` between AutoSync and orchestration codegen. A tuple returned as `(fresh, table)` now maps element zero to the fresh allocation even if the arguments were ordered `(table, fresh)`. An unresolved tensor sibling or conflicting exit still blocks the proof. The general buffer-root collector can retain several writable candidates. Only proved identities can justify separation in AutoSync.

Use `ce42ec999` as the code comparator. Regenerate the following host matrix from [the whole-model driver](../../../../tests/ut/ir/transforms/qualify_qwen_whole_model.py) with pypto-lib `182990263ee87ef29c835ead20a716e3f4aa3d19`, PTOAS 0.80, A2/A3, 40 layers, batch 1 and prefill sequence 256. Use `conservative_prefix`, scalar GM DMA enabled, may-alias, no disjoint pairs, and the PTOAS insertion audit. Keep the [entry-value patch](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/qwen-entry-values.patch) confined to the snapshot comparator. Apply the [decode ABI patch](../../../../tests/benchmarks/prefill_sync/upstream61/decode-entry-abi.patch) to both library copies before the snapshot patch. Use `--audit-cached-gm` for each of `qk_pv_partial_plan`, `qk_pv_single_block` and `qk_pv_single_block_0` in prefill, and `attn_swpipe` in decode. Add `--require-pypto` only for snapshot runs.

| Entry contract | Prefill owned | Decode owned | Required comparison |
| --- | --- | --- | --- |
| Ordinary | 26/32 | 32/34 | Preserve the eight refusals unless a new proof accounts for every writer and the observed value. |
| Explicit entry values | 32/32 | 34/34 | Preserve all copies and entry semantics. Check downstream insertion in each of the three comparisons below. |

Compare per-leaf planner, ownership, first refusal, emitted kernel hashes and orchestration hashes. The reviewed change matched all 132 kernel files and four orchestration files. Record any intentional change by leaf with the old and new proof and the replay result. A compiler refusal, PTOAS delegation and PyPTO conservative ownership are three separate outcomes.

1. **Normal compile.** Check `module_requested_insertion` per unit. Ordinary requests insertion on 29/29 prefill and 33/33 decode units. Snapshot requests it on 26/29 and 32/33. Only the four recovered mixed units explicitly disable it. A module request alone does not establish who synchronized each leaf.
2. **Insertion-disabled replay.** Compare the emitted C++ to the normal run. Ordinary matches 26/29 and 32/33. Snapshot matches 29/29 and 33/33.
3. **Strict snapshot replay.** Run [verify_whole.py](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/verify_whole.py) on each snapshot output with a fresh destination. The review reproduced all 62 effective commands with `--enable-insert-sync=false` and identical kernels and orchestration. Removing prefill's block-table copy delegates six leaves. Removing either decode copy delegates two.

## Upstream compatibility before further optimization

**Ownership boundary.** Mainline policy in `.claude/rules/pass-synchronization.md` assigns ordinary local synchronization to PTOAS. This branch experiments with an explicit alternative through `PassContext.enable_pypto_autosync`, off by default. Keep shared proof utilities and tests independent of that option. Do not insert local synchronization into selection, storage, communication or emitter passes. Keep the fork's existing planning and lowering behind the opt-in path. Any proposal to change mainline ownership needs a separate policy decision.

**Port #3886 first.** A non-mutating branch comparison with `git merge-tree --write-tree --name-only HEAD upstream/main` at the reviewed tips found content conflicts in `src/codegen/pto/pto_buffer_codegen.cpp` and `src/codegen/pto/pto_codegen.cpp`. Resolve by responsibility when updating the branch. Keep the compatibility change separate from new precision work.

- Adopt upstream's internal `BufferIREmitter` in `src/codegen/pto/buffer_emitter.h`. Keep `PTOCodegen` as the dispatcher and preserve the scoped active state, reset and error recovery. Do not reinstate `EmitCoreState::buffer_ir` or the removed Buffer methods in the public header.
- Move the branch's preflight and native variant dispatch into `GenerateFunction` and `TryEmitCall` on the emitter. Keep the backend as the source of variant, effect and target decisions. Retain the raw workspace parameter ABI, per-use slot normalization, physical subview provenance through reshape and partial-select qualification. Keep per-function Buffer state local to the emitter. Use narrow interfaces such as `SetCurrentResultBuf` for shared services. Avoid direct dependence on Tile-only state.
- Preserve the stricter delegated slot restrictions. Only a verified owned unit may use the branch's extra forms. Alternate Tile, delegated Buffer and owned Buffer functions on a reused code generator, including a failing preflight followed by a valid call. Compare against fresh generators for stale slots, subviews, workspace state and target flags.
- Rebuild on the integrated tip. Compare AutoSync-off output against upstream with matching inputs, planner and target. Compare AutoSync-on output against `ce42ec999`. Exercise `test_partial_select_sync.py`, slot, peer-workspace, register-bundle and A5 ownership tests, then repeat the Qwen matrix. Require an explanation for every delta before rebasing the comparator.

**Reuse #3876 as a boundary test.** Run the hidden-writeback and `GENERATED` cache reuse checks in `test_provider_jit_binding.py`. On supported A5 configurations, check `BINARY_READY` reload with `test_cannbotdsl_jit_persistent_ready_reuse` in `tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py`. A ready external binary supplies no new native effect or event claim. Preserve ambiguous external declarations and unknown write reach as refusal controls.

## Item 2 — Scalar GM visibility

### 2A. Establish what the current pipeline proves

Upstream #3811 runs `VerifyScalarStaleReads` from `src/ir/transforms/insert_comm_fence_pass.cpp` on functional InCore bodies with cached reads and bypass writes. It sees the final communication markers. Its `KernelFacts::Location` and transition system in `scalar_stale_read.cpp` recognize definite address histories. Unknown addresses can escape diagnosis. Successful verification supplies no evidence that two external arguments are disjoint.

Pin the order in `src/backend/ascend/ascend_lowering_passes.cpp` and `python/pypto/ir/pass_manager.py`. Selection and optional AIV scalar DMA staging precede `InsertCommFence`. `LowerTileToBuffer` follows the diagnostic. Only the opt-in pipeline appends `RealizeSync`. In `utils/buffer_scalar_staging.cpp` only unannotated eligible operations can stage. Vary DMA independently of AutoSync and inspect which operations actually reach each pass. A5 bypass writes have no Buffer recipe here. Test Functional fallback or the applicable diagnostic for those writes.

1. Extend `tests/ut/ir/transforms/test_scalar_stale_read.py` through the default pipeline with AutoSync disabled and enabled. Capture the first failing pass and all three source locations. Check that an earlier transformation cannot turn a known stale read into a successful owned kernel. Keep unsupported target diagnostics distinct.
2. Run the same address cases through selected Buffer IR where a legal lowering exists. In `test_ordinary_cached_gm_read.py` exercise both fused and staged paths, including direct Buffer IR that never passed through `InsertCommFence`. In `test_reg_bundle.py` keep the A5 bypass helper as a separate control.
3. Record the access kind at selection, the actual lowered instruction, the proof required and the final owner. A staged AIV load uses MTE2 and a local read. A retained pointer read uses `buffer.gm_read`. The A5 helper uses `buffer.gm_read_bypass`. Keep those three paths distinct.

| Example | Required result |
| --- | --- |
| Cached read of `a[i]`, bypass write to `a[i]`, fence, cached reread | Preserve the upstream stale-read diagnostic. A pipeline barrier cannot repair a stale cache line. |
| Insert a covering invalidation and fence before the reread | Clear this local diagnostic. Still require valid placement, ordering and a supported native contract. |
| Invalidate an unrelated address, skip the invalidation on one branch, or revisit the address on a backedge | Exercise the exposed path. Retain upstream diagnostics for proved hazards and deny ownership for unresolved hazards. |
| A `while` test reads the same address after a bypass write | Check `flatten_call_expr_pass.cpp` materializes the initial read and each subsequent test. A hoisted one-time read changes the program. |
| Two `split_aiv` blocks access the same location | Reuse `test_expand_mixed_kernel_a5.py`. Check same-lane stale reads and different-lane histories independently. Silence on different lanes proves no inter-lane ordering. |
| An invalidation with `comm_acquire` or a nearby but different base | An elidable marker and shape-only coverage cannot clear a stale history. Exercise whole-cache and matching-base positive controls. |
| Two external descriptors with unknown overlap | Keep the original alias obligation even when the local checker reports no issue. |
| Producer, cached reader, next overwrite | Remove publication, pickup ordering and retirement independently. Each missing fact must block ownership unless separation is proved. |

### 2B. Share classification and preserve independent proofs

Today `OrdinaryGmUses` and `GmAliasPartition::CertifiesCachedRead` recognize an operation name while `NativeGmEffects` and dispatch summaries inspect `RequiresReadOnlyGM()`. Reconcile these paths in `src/ir/transforms/utils/sync_gm_invocation.cpp` with `src/backend/ascend/buffer_sync_contract.cpp`. First add a parity test on every supported scalar variant. Reuse the existing native effect accessor where sufficient. Introduce a typed distinction only if two legal variants require different proofs.

- Reuse `op_predicates::IsDCacheBypassRead/Write` before lowering. In `select_buffer_ir_functions_pass.cpp` and `lower_tile_to_buffer_pass.cpp` preserve the selected access policy. Never infer a bypass contract from a scalar result type.
- Share the access classification and operand identity. Check parity in `physical_sync_allocation.cpp` (`CheckCachedGmRead` and native claims), `closed_prefix_sync.cpp` (including token-free ownership), `conservative_sync_dataflow.cpp`, `peer_local_effects.cpp`, exact import and the invocation audit. Preserve unknown implicit writes and unsupported calls. Do not cache a fully qualified native operation by call pointer across contexts. Discovery lacks the target-specific backing and placement evidence checked by `SyncFootprintResolver::QualifyPayload`.
- If changing `NativeGmEffects`, index formal positions and written storage identities once. Replace repeated linear searches and the scalar-read × write scan with equivalent membership checks. Keep the bounded caller proof for possible aliases. Check a growing family of distinct formals and shared aliases against the small exhaustive reference.
- Keep the local history diagnostic upstream. Do not duplicate its address walker in AutoSync or export a success bit on a function. If 2A exposes a lost diagnostic, fix the first stage that changed or dropped the access.
- On A2/A3 TensorMap only, use `sync_task_occurrence.cpp` for task ordering. Early resolve can allow cached pickup too early even when execution is ordered. Check retirement before overwrite independently. On A5 or HostBuildGraph (HBG), preserve the absence of this proof. A same-dispatch conflict needs separation, a certified protocol or explicit entry values.

The acceptance rule for a possibly overlapping cached reader is illustrated below. Each predicate ranges over the relevant dynamic occurrences.

```text
for each possible conflicting writer:
    if proved_disjoint_or_mutually_exclusive: continue
    if same_dispatch: require a certified local or peer ordering and visibility proof
    if writer_can_precede: require publication before reader pickup
    if reader_can_precede: require reader completion before overwrite
```

**Accept 2** when the diagnostic matrix and [entry replay](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/replay_entry.py) pass, all missing-edge controls still refuse, and per-writer outcomes match the comparator. Run the ordinary, peer, partial attention table, entry-value, stale-read and register-bundle suites. If classification already agrees and the only gap is coverage, land tests alone. No new ownership target is required here.

## Item 3 — Rotating slots through nested regions

### 3A. Pin the native representation

Upstream #3814 already supplies `CanonicalSlotCollector`, `BufferLoopSlotUses` and `multi_buffer_geometry.h` under `include/pypto/ir/transforms/utils/`. Selection and PTO emission use them. `src/codegen/pto/pto_buffer_codegen.cpp` applies stricter co-live selector checks to delegated functions. A PyPTO-owned function can have an independently proved selector. Preserve both policies.

Compare three fixtures in `test_slot_index_normalization.py` and `test_slot_sync_import.py`. Use a Tile input lowered by this branch, a directly constructed Buffer function with `slot(ring, i)`, and the equivalent explicit modulo. Round-trip the Buffer inputs through serialization. For each use record the ring, base, physical stride, original frame, original selector, effective selector, slot and accessed byte window. Compare the native representation and an independent small execution. Distinct region names alone cannot prove separation.

### 3B. Feed qualified selectors into exact and conservative analysis

On this branch `lower_tile_to_buffer_pass.cpp` already uses `canonical_slots_.normalized_indices` when materializing a handle. Upstream #3814 proves bounded direct IVs without requiring that extra modulo. A raw Buffer input can bypass the branch's Tile rewrite. Check `SlotCoordinates` in `placed_sync_import.cpp` and the range hull and modular fiber in `sync_footprint_resolver.cpp`. Proceed only if 3A shows a real route, precision or emission difference. If all three agree, keep the regression and skip the rewrite.

```text
ring = alloc_multi(2, base=4096, slot_bytes=512)
for i in range(0, 2):
    tile = slot(ring, i)         # equivalent here to slot(ring, i % 2)
    load(gm[row=i], tile)        # keep the original GM coordinate
```

For full-slot accesses the two physical windows are `[4096,4608)` and `[4608,5120)`. A third direct visit is out of bounds. A third modulo visit returns to slot zero and must respect its last reader.

1. Reuse the existing per-destination proof in `SyncRegionImport`. Preserve `LookupAtCut` on the original assignment and operand. Derive a normalized slot coordinate from that evidence separately. A synthetic expression has no recorded range at the old cut. Keep scope and verifier checks, recompute after cloning or reloading, and never replace the payload IV globally.
2. In `sync_footprint_resolver.cpp` and `placed_sync_import.cpp`, derive first slot and step from the same qualified expression. Use widened arithmetic for offset, stride and last increment. Check the physical stride including padding. Keep frame and scope validation in `QualifySlot`. Preserve independently proved AutoSync forms outside the delegated subset.
3. Feed the resulting slot information through `sync_region_boundary.cpp` and `composed_sync_region.cpp`. Preserve the enclosing visit key, skipped branches, sibling resets and backedges. Retain an enclosure when only a range is proved. Unknown placement cannot certify a definite overwrite or free an event. Retain peer restrictions in `peer_local_effects.cpp` until the same evidence is available there.
4. Remove duplicated selector decoding only for the migrated forms. Keep the recurring-reader phase budget separate from the native maximum slot count. Never raise a solver budget to make an admission test pass.

**Accept 3** with the following independent controls.

- Test a one-slot ordinary allocation, rings of 2, 3 and 16, partial orbits, a non-coprime step, an empty loop, sibling loops and a skipped inner reader. Reject narrowing, negative indices, a mismatched modulus, a foreign frame and a wrapping final increment. Preserve valid fallback behavior for separately qualified selectors.
- On small cases compare the original addresses and all required completion-to-issue relations against replay, including two readers of one slot. Require the same-slot wait and leave a proved alternate slot available on exact routes. Verify consuming event reuse across the backedge and report executed flags, barriers, guards and excess ordering separately.
- Exercise exact-only, forced conservative and ordinary selection in `test_slot_sync_import.py`, `test_regional_slot_composition.py`, `test_streamed_slot_composition.py` and `test_peer_loop_slot_order.py`. Exercise delegated emission in `test_lower_tile_to_buffer_slots.py`. Compare 65 and 1,025 visits at fixed shape to check that import work does not expand the trip count. Include a held-out nested loop using the same instructions.

## Item 4 — A5 runtime boundaries and native effects

### 4A. Preserve launch and completion semantics

Start this regression work independently of 3B. Use #3836, #3848 and #3865 to test calculated task IDs, deferred waiters and phase anchors. Follow the actual launch ABI through `inline_functions_pass.cpp`, `orchestration_task_dispatch.cpp` and `sync_task_occurrence.cpp`. Preserve the existing TensorMap restriction on managed table rewrites in `token_sync.cpp`.

| Input | Evidence to check | Failure control |
| --- | --- | --- |
| A helper uses one computed task ID twice | The producer expression is evaluated once, both uses depend on the same submission, and the result survives serialization. | Drop the dependency on one executable branch. The affected order must remain unproved. |
| HBG launches with remote signals | Check `(may_defer, phase_anchor)`. Independent work gives `(0,0)`. Notify, ordinary wait, managed AIV peer collectives and CCU allgather give `(0,1)`. A marked deferred waiter using `defer_wait` gives `(1,1)`. Check the union across SPMD and mixed launches and inside recorded Graphs. | TensorMap emits neither HBG hint. Neither hint proves GM publication, pickup order or a dependency between independent siblings. |
| A5 mixed shared-L1 pair | Compare the original and lowered cross-core operations, lane order, authored drains and ownership of both endpoints. | An unsupported endpoint or resource conflict prevents partial publication. Keep EVENT, BUFID and manual-credit domains separate. |

Use `test_inline_functions.py`, `test_orchestration_task_deps.py`, `test_orchestration_codegen_graph.py`, `test_a5_sync_ownership_target.py` and `test_resident_mat_codegen.py`. Check both runtime modes where supported. Preserve existing communication fences and cross-core ordering. Any change to that protocol requires a separate design. Validate A2/A3 TensorMap order separately. On A5/HBG check emission and refusal only. Use [the launch ABI](../codegen/01-orchestration_codegen.md) for the two independent flags.

### 4B. Pin native exclusions and the boundary for future ownership

The current upstream fixtures below are regression controls. Retain their current routes. A proposed expansion needs a reachable Buffer form and a separate review of all effects and resource claims before any solver or ownership change.

| Control | Existing behavior and test | Bound on future work |
| --- | --- | --- |
| Padded singleton TLOAD (#3837) | Reuse the INT32 load and fillpad case in `test_pto_codegen.py`. `UseSingletonTransferView` in `src/backend/ascend/pto_ops_memory.cpp` changes only the transfer view. Preserve the consumer layout. This case is outside the full-valid FP32 A5 DMA pilot. | Keep delegated. A future Buffer proposal must compare ND and DN, empty and singleton loads, fillpad and neighboring writes, including rounded native bytes. |
| Binary column sum (#3810) | `src/backend/ascend/pto_ops_elementwise.cpp` registers an allocation alias rule excluding scratch operand 1 from destination reuse. `SupportsLogicalBufferAxis` in `src/backend/ascend/buffer_axis_recipes.cpp` keeps the two-input form on Tile. | Run `test_a5_binary_col_sum_output_is_disjoint_from_scratch` in `test_memory_reuse.py` for 63 and 64 rows × 192 columns with PYPTO and DSA_RP. Assert Tile retention and disjoint storage. Do not add a scratch recipe or a barrier for an illegal overlap. |
| Scalar bypass helper | Keep [the existing pilot limits](61-local-autosync-upstream-contracts-plan.md). Recheck emitted helper identity, resource claims and runtime binding after 2B and 4A. | Require native caller/helper linkage, control-register preservation, a visible producer value and reader retirement before overwrite. Remove each edge separately. Remain delegated until the A5 evidence exists. |

**Accept 4** as a host compatibility change when the runtime matrix, emitted code, replay and rejection controls pass. Treat each new ownership decision as a separate change with verified target effects, native resources and a device correctness result. Keep device instructions and bundles outside the repository.

## Disposition of the other upstream changes

| Upstream changes | How to use them |
| --- | --- |
| #3838, #3849, #3853, #3868, #3872 | Extend item 1 through public-pipeline Call and Submit cases. Project reordered outputs past an injected workspace or hidden collective writeback, consume the submitted task ID and check the emitted argument and GM root together. Keep missing or conflicting mappings unqualified. |
| #3751, #3850 | Exercise `test_materialize_async_sessions.py`. Two transfers may share a session but retain distinct events and completion modes. Vary runtime collective core counts without inferring local completion from them. |
| #3821, #3823, #3834, #3827 | Reuse `python/pypto/torch/interop.py` and Torch interop and launch tests for offset views, registration lifetime and runtime alignment. A registered storage handle supplies no no-alias guarantee. Where supported, check disjoint and overlapping views of one owner before enqueue. |
| #3812, #3832, #3842, #3867, #3871, #3835 | Trace `pl.select` separately on Tile and register inputs. Keep VMI, VF and SIMT in their own emitters. A register predicate or increased VPTO layout limit supplies no Buffer operation contract. |
| #3813, #3817, #3779, #3841, #3851, #3874 | Use the upstream test runners and fixtures when relevant. These commits require no planner or CI edits. |

## Landing order

Port #3886 and check #3876 with output parity first. Then run 2A and 3A. Implement 2B only for a demonstrated inconsistency or duplication, and 3B only for a measured loss. Keep 4A and 4B as independent compatibility tests. Review each change against its negative controls and all four baseline runs. Run the backend boundary check, CTest and affected Python suites from the same build. Preserve public APIs and defaults. If emitted schedules change, compare ordering and executed synchronization costs before deciding on device timing. Unchanged output needs no new timing campaign.
