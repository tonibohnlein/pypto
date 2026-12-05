# Using upstream IR and backend contracts in local AutoSync

This implementation plan uses upstream `de35597f1` and the rebased AutoSync head `37634be14` as its baseline. Its goal is to make the same facts available to ordinary and mixed endpoints, to exact and conservative analysis, and to local resource verification. The compiler continues to preserve programmer-authored cross-core and distributed protocols. Each gate has an independently reviewable change and a condition for acceptance.

## What the rebase already uses

| Upstream changes | How they reach AutoSync |
|---|---|
| Structured control-flow bodies (#3652, #3703) | Visitors consume statements and separate yield operands. Rewrites preserve loop-carried values and branch results. |
| Explicit result storage (#3581), slot specialization and disjoint loop seeds | Footprints follow placed allocations, offsets and selected slots. The integration fix `37634be14` preserves a dominating selector across nested regions during PTO emission. Dynamic selections still require a proof for the queried visit. |
| Submit TaskId capture (#3628) and single-result `tensor.write` aliases (#3675) | Caller analysis uses the captured task and follows the declared output-to-input storage alias. Gate 3 extends this evidence to registered tuple-result aliases. |
| Ascend backend refactor and Simpler runtime update (#3676) | Operator support and target resources are available from the selected backend. The pinned A2/A3 runtime still invalidates scalar cache at pickup before the early-dispatch doorbell. This preserves the existing distinction between pickup and execution dependencies. |

The reference build generated all 29 prefill and 33 decode native units under both external GM policies. PyPTO owned 26/32 prefill and 32/34 decode leaves with may-alias GM, and 30/32 and 34/34 with separated allocations. These are ownership counts. A change to one of them needs an explanation at the first affected proof. The preceding work defines the [region-composition contract](56-local-autosync-region-composition-plan.md).

## Gate 1 — Prove what an insert overwrites

**Problem.** A partial `Acc → Mat` insert can currently acquire `writes_full_view` from the fully valid destination descriptor. The inserted rectangle can be smaller than that descriptor. Conversely, the exact full-matrix path uses the same eligibility helper to derive `definite_overwrite`. An unconditional exclusion would discard a valid proof. This is a defect in the facts returned by the resolver. An emitted misordering still needs a witness. [Footprint resolver](../../../../src/ir/transforms/utils/sync_footprint_resolver.cpp)

**Change.** Derive both facts from the selected implementation's written geometry. Establish coverage of the current view in its own physical coordinate basis before setting `writes_full_view`. Establish a concrete slot and a definite physical byte interval before publishing an absolute overwrite. Account for source validity, destination offsets, layout, pitch and bytes that the native instruction actually writes. Retain outstanding accesses on every uncovered byte. Leave uncertain footprints conservative.

**Accept when** a direct resolver test distinguishes an offset partial insert, a genuine full insert, and a full insert into a rotating slot with unresolved address. Replay an outstanding reader on the untouched part followed by an overwrite, and a reader on the inserted part. Exercise differently pitched aliases and a disjoint control through both applicable analysis routes. Require every original completion-to-issue dependency and preserve the full-insert precision control.

**Gate 1 host result.** The resolver from `37634be14` fails the new assertion on a rotating slot: two partial inserts together touch the entire slot, and each incorrectly claimed a full write. The revised resolver distinguishes both partial visits, a full fixed-slot write, and a full moving-slot write. Direct controls cover an unproved offset and source validity changed through an alias. Independent command replay on the exact and conservative paths checked reads of both the inserted and untouched blocks through the following full overwrite. The storage, slot, regional, physical-planning and peer regression runs passed 277 Python cases and all 12 CTest checks. Hardware execution and whole-model recompilation were outside this gate.

## Gate 2 — Align FIFO admission with the actual operation schema

**Finding.** The public builder already rejects active `pre_quant` or `pre_relu` without `dst`. Supplying `dst` selects the distinct `tile.tpush_to_aiv_direct` operation. The ordinary Tile FIFO push registers `id`, `split` and `lane_stride`. Current Buffer selection already excludes `lane_stride` and split transfers. The reported one-argument public-DSL crash therefore needs a different reproducer. [Public builder](../../../../python/pypto/ir/op/_tile_cross_core.py) · [Registered operations](../../../../src/ir/op/tile_ops/cross_core.cpp) · [Buffer admission](../../../../src/ir/transforms/select_buffer_ir_functions_pass.cpp)

**Change.** Trace a normal FIFO push, a legal direct writeback and a raw IR call carrying an undeclared attribute through validation, selection and lowering. Check the initializer's typed epilogue independently of the push. Where two consumers can disagree on a *valid* FIFO form, share the supported-signature check between Buffer admission and native-site binding. If the IR constructor already diagnoses a malformed form, pin that behavior with a control and close the report there. Preserve direct-mode attributes and authored cuts.

**Accept when** the ordinary supported FIFO still lowers, a valid unsupported variant retains its native Tile behavior, and illegal attributes produce a deterministic diagnostic before Buffer emission. Verify both endpoints of a real FIFO fixture. No change to automatic cross-core synchronization is needed.

**Gate 2 host result.** At `d6fd939bd`, an explicitly typed FIFO push with `pre_relu` passed selection and failed during Buffer lowering. Selection now checks the registered Tile attributes, and native transport binding checks the attributes forwarded to the corresponding Buffer operation. An ordinary pair lowers both endpoints. A lane-strided push or pop keeps both endpoints in Tile IR. A typed FIXPIPE initializer also stays on the Tile path, and its A5 PTO is byte-identical with Buffer selection enabled and disabled. PTOAS compiled the typed epilogue and direct writeback controls. The peer and code-generation run passed 131 Python cases, and all 12 CTest checks passed.

## Gate 3 — Recover declared tuple aliases in caller proofs

**Change.** In `RootInventory::SourceOf`, resolve the selected field with `TupleResultAliasOperands(call)` and recurse on the remaining projection path. Preserve current single-result handling and call-return summaries. A missing mapping, opaque result, invalid index or ambiguous reaching definition yields unknown provenance. This recovers the identity of a transfer destination. Execution order, DMA completion and scalar-cache visibility each still require their existing evidence. [Alias API](../../../../src/ir/transforms/utils/result_alias_utils.cpp) · [Caller analysis](../../../../src/ir/transforms/utils/sync_gm_invocation.cpp)

**Control-flow follow-up.** Check the public flattened path and a standalone IR body with an effectful call in a yield operand. When the occurrence prover cannot model the effect, invalidate the affected task fact or refuse the proof. Preserve pure yielded values. [Occurrence prover](../../../../src/ir/transforms/utils/sync_task_occurrence.cpp)

**Accept when** a declared destination projection reaches its original formal through a tuple binding and a wrapper, an event projection supplies no tensor origin, and a repeated or skipped update cannot certify a stale destination or TaskId. An unordered writer to that destination must still block the cached read. Exercise both automatic and manual submit scopes.

**Gate 3 host result.** Caller analysis follows the operation registry's destination-field alias through nested tuple bindings and a forwarding wrapper. In automatic and manual scopes, command replay removed the load-to-store wait for distinct destinations and preserved it for a shared destination or a possibly skipped update. An event supplied to a tensor formal remained unknown. A cached scalar read still required an independent proof that no unordered write could reach its storage.

A separate regression exercised a task-ID array overwrite inside a yielded tuple. The pre-gate prover accepted the stale dependency in standalone IR. The revised prover declines the unmodeled yield. After `FlattenCallExpr`, it sees the overwrite and rejects the dependency on the merits. Both paths accept the read-only control.

All 339 Python tests in the caller, transfer, flattening and related suites and all 12 CTest checks passed. Recompiling unchanged 40-layer Qwen produced the same routes and byte-identical generated C++ as the rebased reference for every prefill and decode unit under both GM policies. Ownership remained 26/32 and 32/34 with may-alias GM, and 30/32 and 34/34 with the separated-allocation contract.

## Gate 4 — Ask the selected backend for local synchronization capabilities

**Change.** Register the existing A2/A3 `LocalSyncExecutionContract` as a typed extension on Backend910. Pass the selected backend or resolved contract through admission, native claims, allocation and tape verification. Keep architecture strings at toolchain and serialized target-identity boundaries. Revalidate a deserialized plan against its selected backend. Reserve resource counts for the resource catalog and operation support for the upstream registry. Neither alone supplies byte effects or native completion guarantees. [Execution contract](../../../../include/pypto/backend/common/buffer_sync_contract.h) · [Backend910 registration](../../../../src/backend/910/backend_910.cpp)

**Accept when** a backend without the capability declines ownership, selecting different backends in the same process cannot leak support or resource pools, and the rebased A2/A3 corpus retains the same ownership, routes and generated output. Audit remaining target-string checks by responsibility. A string used to select a PTOAS toolchain is legitimate.

**Gate 4 implementation.** Backend910 registers the local execution contract. The fused pass checks the selected backend before admitting an ordinary leaf or a mixed unit. Staged lowering checks it before accepting an already-owned leaf. Native effect recovery, event allocation and command-tape verification use the backend’s pipe and completion rules. Event counts still come from its resource catalog. Scalar access, accumulator trim and column-broadcast encoding during Buffer lowering use the separate Buffer IR specification, including when AutoSync is disabled.

**Target identity audit.** Portable plans and existing analysis APIs carry the catalog’s target identifier. Imported plans must match the requested target and that backend must provide an execution contract, even if the command list is empty. The compatibility lookup rejects ambiguous identifiers. The mathematical importer can still analyze an unknown target without certifying native claims. The PTO emitter retains architecture selection for native instruction attributes, and PTOAS retains its toolchain target. The A5 event catalog alone confers no local AutoSync ownership.

**Gate 4 host result.** All 12 CTest checks and 288 focused Python cases passed. A same-process 910 → 950 → 910 test exercised ownership and a restored physical function. A separate test rejected a foreign target and a relabeled empty plan. Both GM policies reproduced the reference routes, ownership, generated C++ and downstream insertion audits for all 29 Qwen prefill and 33 decode units. Against a capture made immediately before rebuilding, the persistent GEMM retained its exact geometry route and the swizzled-tail GEMM retained regional prefixes. Both emitted byte-identical PTO and C++.

The wider suite had 1,481 passes and 14 failures. The same 14 selectors failed with the saved pre-Gate-3 extension. Eight scalar bridge cases establish GM separation at insertion and omit that assumption at lowering. Six packed-column cases expect delegation where the compiler already takes ownership. No device benchmark was run for this migration.

## Gate 5 — Model A5 authored credits at their real scope

**Change.** Upstream accepts `system.get_buf/rls_buf` on AIC and AIV, while the catalog currently describes only AIV credits. Confirm whether equal IDs on AIC and AIV refer to separate physical pools or a shared bank in the pinned backend before choosing pool keys. Represent core, pipe, credit ID and acquire/release effects accordingly. Preserve dynamic IDs conservatively. Review the three consumers separately: GM write summaries can use a documented absence of user-memory writes, scheduling must preserve an authored resource effect, and command folding must preserve acquire/release order and multiplicity. An acquire or release alone supplies no general local completion certificate. [Resource catalog](../../../../src/backend/ascend/ascend_sync_resources.cpp) · [Authored API and legal pipes](../../api/system.md)

**Accept when** A5 AIC covers M, FIX, MTE1 and MTE2, AIV covers V, MTE2 and MTE3, and typed MTE2 uses the correct core. Exercise IDs 0 and 31, an invalid literal, a dynamic ID, ambiguous MTE2, and surrounding flags. Preserve the A2/A3 zero-capacity behavior and current A5 AutoSync ownership policy. If the physical namespace cannot be established, retain conservative claims and document the outstanding question before changing allocation.

## First new operation after the migration

Select one newly supported A2/A3 FIXPIPE **local** form from #3648, #3650 or #3645 after verifying its native implementation and the exact overlap with current Buffer admission. Record the selected pipe, source, scale or workspace reads, destination write window, accumulator phase and native resource claims. Import it through the shared operation and footprint contracts. Use an offset or partial update, a true full overwrite and an aliased negative control. Check empty updates for a native preservation copy when source and destination storage differ. Expand admission only when lowering, native code generation and independent byte/event replay agree. A5 direct peer writeback and distributed progress have separate contracts.

## Integration and acceptance order

Land the insert proof first. Close the FIFO report at the earliest layer that reproduces it. Review caller provenance independently. Land the typed backend contract before the A5 catalog change. Keep new native operation admission in its own commit so a change in coverage can be attributed.

Use the same pins and GM policies as the rebased baseline. Run focused footprint, peer/FIFO, caller and resource tests at their respective gates. At integration, compare Qwen prefill/decode routes and generated units plus persistent and swizzled-tail TileLang GEMMs. For intentional plan changes, compare required and excess producer-completion relations at fixed payload order, event consumption before republication, executed flags/barriers and guard evaluations. Record compiler time separately. Compare pre-existing failing selectors against the baseline. Device qualification is required for new native behavior or a speed claim.
