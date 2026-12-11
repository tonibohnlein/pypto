# Local AutoSync integration after the rebase onto 95a44cf35

Proposed work on `codex/pypto-autosync-clean` at `19ec1b974`, covering upstream `540da71f3..95a44cf35`. Start with Gate 1. Gates 1–2 address a concrete loss of precision on A2/A3. Gates 3 and 4 qualify individual native instruction variants independently. Gate 5 is a separate A5 pilot. Each gate can land on its own.

## What the rebase already delivers

| Upstream changes | Disposition |
| --- | --- |
| #3774, #3787 | Buffer IR models supported cube-to-vector FIFO borrows and releases. Upstream owns GM publication and acquire around cross-core rendezvous. AutoSync preserves the protocol, including a fence immediately before a hard mixed-core rendezvous. Only target-qualified completion may discharge local debt. Keep the live-borrow, standalone-fence and rendezvous controls. |
| #3781, #3764, #3776 | Invocation proofs use the complete Submit argument list. The signature verifier checks parameter directions. Both JIT paths share AutoSync cache-option identity. Exercise these production interfaces in qualification. |
| #3745, #3809 | Physical pitch survives slicing and call boundaries. Cached scalar reads already accept explicitly packed ND metadata. Dense DMA still loses precision on explicit views. Gates 1–2 address that gap. |
| #3770, #3780, #3800, #3762, #3801 | Use common traversal when the transfer function is shared. Keep branch joins, zero trips and backedges explicit in proofs. TileStoragePlan and FunctionState organize code generation. Placed IR remains the planner's input. |
| #3722, #3798, #3784, #3799, #3752 | Gate 3 uses Cube geometry and MX scale provenance. Gate 4 covers partial select. Gate 5 covers scalar D-cache bypass. |
| #3790, #3739 | Distributed submission ordering and collective protocols belong to the runtime. A whole-run FIFO gives no pickup, cache-visibility or overwrite proof between tasks inside a Qwen invocation. |
| #3767, #3769, #3768, #3750, #3765 | RegScope instructions, traced values and host tensor formats need a concrete Buffer lowering and effect contract before they can expand local ownership. No solver changes are scheduled for these commits. |
| #3806, #3766, #3772, #3791, #3802, #3778, #3771, #3763, #3758, #3754 and its revert #3777 | Reuse profiling, test, build and packaging infrastructure where applicable. These commits supply no local dependence rule. |

## Gate 1 — Recover explicit packed ND DMA footprints

Start with supported rank-two A2/A3 Vec loads and stores and full-row Acc stores, using static capacity and the existing native alignment checks. Factor the common layout test around the upstream row-major stride builder. Use that test for explicit and implicit packed layouts. Preserve each operation's dtype, valid-shape, burst and coordinate restrictions. Keep the original GM descriptor identity.

Accept an explicit TensorView only for ND, full or absent valid shape, null padding, no C0 blocking and exact row-major strides. Audit peer transfers in `peer_local_effects.cpp` and distinguish address geometry from allocation provenance at every `IsPlainTensor` and original host-extent check in `sync_gm_invocation.cpp`. A packed slice alone supplies neither a fresh allocation nor a selective-disjoint pair.

Wire this through both `ResolveDenseGmTransfer` and finite-Vec's `GmAccess`. Inspect the compact importer's plain-tensor checks individually and migrate only the ones that assume packed addressing for the same operation. Preserve visit-specific bounds in each exact recognizer. The conservative planner can use the same geometry to exclude impossible overlaps. An unresolved pitch or offset produces a may-access enclosure, and cannot establish a definite overwrite. [Footprint resolver](../../../../src/ir/transforms/utils/sync_footprint_resolver.cpp) · [Finite-Vec importer](../../../../src/ir/transforms/utils/exact_finite_vec_sync.cpp) · [Compact importer](../../../../src/ir/transforms/utils/placed_sync_import.cpp)

**Accept** when implicit and explicit packed descriptions of one fixture yield the same physical addresses, route and executed commands under each of exact-only planning and forced conservative planning. Record the byte ranges actually used to decide overlap so two equally imprecise plans cannot pass. Include a disjoint pair, an overlapping writer/reader that must wait, two potentially aliased external formals and a non-packed control. Compare the emitted schedule against an independent byte oracle. Extend the existing [GM alias tests](../../../../tests/ut/ir/transforms/test_exact_gm_alias.py) and [conservative storage tests](../../../../tests/ut/ir/transforms/test_conservative_sync_storage.py).

### Gate 1 host qualification

The A2/A3 resolver reports FP32 Vec windows `[288,320)` and `[320,352)` on a 128-byte row pitch, and `[0,2048)` for the full-row Acc store. A shifted external descriptor remains a possible alias. Pitched, clamped, padded, DN and NZ controls all decline the packed refinement. [Resolver assertions](../../../../tests/ut/cpp/refactor_b_test.cpp)

In the six-transfer replay, reading back the row just written requires a completion edge. Reading the adjacent row removes that edge. Exact geometry executes three flag pairs in the overlapping case and two in the disjoint case. Forced conservative planning executes two and one, respectively. Each route emits identical commands, literal IDs and payload order for explicit and implicit packed descriptors. The flat AIV binder can also realize a same-pipe DMA wait when its recorded payload is still the latest on that pipe. A later independent load makes the same rewrite ineligible. [DMA replay](../../../../tests/ut/ir/transforms/test_exact_gm_alias.py) · [Binding control](../../../../tests/ut/ir/transforms/test_token_sync_lowering.py)

All 132 generated Qwen C++ files matched the pinned comparator across the two GM policies. Per-leaf routes matched, with 58/66 PyPTO-owned under may-alias and 66/66 under selective disjointness. The focused host run passed 570 Python tests and 16 CTest checks. Additional suites exposed ten failures also reproduced on `19ec1b974`: nine fixtures violate the upstream signature verifier and one A5 test expects an older refusal diagnostic.

A guarded three-transfer fixture exercises the finite-Vec importer directly. Both packed representations qualify when the GM load starts at byte 32. Reading back byte zero or supplying an unqualified pitch retains the possible conflict. Restoring the old explicit-view rejection makes the byte-32 test fail in finite-Vec analysis. [Regression test](../../../../tests/ut/ir/transforms/test_exact_finite_vec_sync.py)

## Gate 2 — Model pitched rows across views and nested regions

Bind each call site to a positive constant row pitch; different call sites may bind different constants. A runtime-symbolic pitch stays an enclosure. Start with this bound pitch, unit inner stride and a proven origin. Express each native burst in bytes relative to the backing storage. For example, two FP32 rows of 32 elements at pitch 64 touch `[0,128)` and `[256,384)` when the native transfer covers exactly the active columns. A writer in `[128,256)` is disjoint. A writer in `[256,288)` conflicts. Include native alignment, burst rounding, valid extents and checked offset arithmetic before using this distinction.

First compare accesses through one descriptor. Compare sibling views only when their common backing root and both displacements are proven. Preserve possible aliasing across unrelated external descriptors. Reuse the existing strided-byte overlap logic where its basis matches. Keep blocked GM coordinates distinct. Unknown geometry, overflow or exhaustion of the existing footprint budget must retain all possible conflicts.

**Accept** on a pitched transfer through an outlined call, a compact or finite child followed by a conservative sibling, and a skipped child inside a loop. Replay both branch outcomes and the next overwrite. Cover different call-site pitches, a clamped width, distinct handles onto the same bytes and a one-burst overlap. Require zero missing hazards on every path and show one excess wait removed at a production cut with fixed payload and placement. If admission or binding still blocks that fixture, record the first failing layer before extending the representation. [Regional composition](../../../../src/ir/transforms/utils/composed_sync_region.cpp) · [Conservative consumer](../../../../src/ir/transforms/utils/conservative_sync_dataflow.cpp)

## Gate 3 — Share Cube geometry and qualify actual accesses

Use the selected backend's operand-pair rules, allocation alignment and post-tiling active M/N/K checks. The operand table supplies dtype families. Reuse or extract the upstream active-M/N/K and one-row staging helpers at their owners before consuming them in AutoSync. Start with ordinary GEMM and one-row GEMV. Validate Mat-to-Left staging, Left/Right reads and Acc writes separately. Allocation alignment establishes legal placement. The selected instruction establishes which bytes it accesses. For MX, qualify the scale operand, backing range and native resource claims together before enabling an additional variant. [Operand rules](../../../../include/pypto/backend/common/cube_operand_types.h) · [Alignment](../../../../include/pypto/ir/memory_space.h)

**Accept** with a legal tail and one-row transfer, a neighboring writer inside the native staging range, a disjoint neighbor, a misaligned view and mismatched active K. Record admission, emitted variant and replay for each supported target. Keep the existing [shared-B regression](../../../../tests/ut/ir/transforms/test_shared_rhs_sync.py) on the exact route and exercise its conservative overwrite control. Retire a duplicate geometry check only after its callers use the shared rule.

## Gate 4 — Qualify partial select through the shared variant selector

Upstream Tile codegen selects `pto.tpartsel` for differing physical tile-buffer types or subview backing and `pto.tsel` for matching dense tile-buffer types. The current Buffer recipe names only `pto.tsel`. Implement Buffer emission of `pto.tpartsel` using the Tile physical-view and subview criterion. Compare Tile and Buffer emission for the same placed operands. Qualify mask, both input reads, destination write, parent pitch and any implicit scratch or event reservations for the actual overload. Share selection evidence between codegen and AutoSync. Keep an explicit refusal for any unverified overload. [Tile selection](../../../../src/backend/ascend/pto_ops_select.cpp) · [Buffer native contracts](../../../../src/backend/ascend/buffer_sync_contract.cpp)

**Accept** on PTOAS v0.80 with a dense control, a subview with matching rendered types, and differing physical descriptors. Check the native opcode and byte-conflict replay, including a mask producer and an overlapping destination. Require a specific admission diagnostic if a form cannot reach verified Buffer emission.

## Gate 5 — Qualify A5 scalar D-cache bypass separately

Start with one authored integer bypass read on Backend950 in EVENT mode. Trace the cache policy from DSL through admission, Buffer IR and the actual EmitC/VPTO helper. Use the target capability to qualify the access width, executing pipe, completion and helper resources. Extend helper ownership and replay evidence before claiming the enclosing unit. Bypass removes the scalar cache from this access. Producer publication, aliasing and reader-before-overwrite still need proofs. Keep ordinary cached access and A2/A3 behavior as controls. Qualify writes separately, including their publication semantics. [Current lowering boundary](../../../../src/ir/transforms/lower_tile_to_buffer_pass.cpp) · [Existing bypass tests](../../../../tests/ut/codegen/test_cache_policy_codegen.py)

**Accept host support** with emitted `ld_dev` for the bypass read, the original cached load for the default case, a rejected unsupported target, and independent missing-producer and early-overwrite controls. Verify helper identity, fresh compile, cache hit and staged replay. Device ownership promotion requires a numerical A5 producer/consumer run for the precise supported variant. A missing target contract or toolchain yields a documented refusal. This pilot is independent of Gates 1–4.

## Qualification and release

Use the existing 40-layer host receipts at `19ec1b974` as the comparator. With the pinned model, prefill owned 26/32 leaves under may-alias and 32/32 under selective disjointness. Decode owned 32/34 and 34/34 respectively **after reordering the pinned entry's arguments** for the upstream signature verifier. The [comparator receipt](../../../../tests/benchmarks/prefill_sync/upstream61/baseline.json) pins pypto-lib and the reproducible decode ABI patch. Selective disjointness remains a checked caller contract.

For each gate record the compiler, target, toolchain, fixture, alias policy, route, first refusal, native variant and owner. Compare exact-only and forced-conservative replay on fixed payloads, event consumption and conditional visits. Record executed flags, barriers, guards and code size for changed schedules. Track any ownership or output change against the baseline, including untouched FIFO endpoints and shared-B GEMM. Extend existing production-path tests before adding a test-only API. Device timing is warranted for a demonstrated schedule change on a relevant kernel. The closed prefill guard experiment stays closed. [Previous integration receipts](60-local-autosync-rebase-integration-plan.md)
