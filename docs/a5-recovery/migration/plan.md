# Complete AutoLayout port from upstream main

**Reviewed 2026-12-16.** The compiler engineer and software architect accepted this revised plan. P0 is complete. The next implementation boundary combines F1–F4 and P1–P2.

**Scope.** Bring the full opt-in global layout optimizer and its A5 extensions into `native-auto-layout-a5`. Keep the current Default pipeline, driver verification, artifacts, distributed execution and upstream correctness fixes. Preserve the final solver byte for byte. Leave research-only providers and calibration infrastructure in the donor. No joint tiling, new FIXPIPE pass, retuning or benchmark-specific eligibility rules.

[File-by-file guide](files.md) · [Historical CSV](files.csv) · [Additional destinations](destinations.csv) · [Conflict resolutions](conflicts.md) · [Native implementation and validation](native.md) · [Review record](reviews.md)

## P0 · Completed baseline

| Role | Exact Git commit |
|---|---|
| Parent and clean worktree, main | `359070f35147a05eb5cedc8c0735e88acdfcad26` |
| Common ancestor | `a354d1b2275a888db239d82555cceef314c88388` |
| Original AutoLayout, PR #3539 | `38d07a430f5c67ae3a0acc2865bd04e500e2e915` |
| Final A5 donor | `bb1cb190c191c2feada55259ab710e82612f2f1a` |

This replaces the stacked plan. The existing worktree starts on main. Do not create it again. Its parent predates the AutoLayout integration. Use the foundation to understand intent and regression coverage, then port final behavior directly. The active donor is a descendant of the foundation. No branch merge, whole-tree restore or historical cherry-pick is required.

| Donor delta | Paths | Added | Deleted |
|---|---:|---:|---:|
| Common ancestor → foundation | 87 | 20,668 | 579 |
| Foundation → A5 | 132 | 27,325 | 852 |
| Common ancestor → final donor | 186 | 47,452 | 890 |
| Combined production subset (src, include, python) | 104 | 22,799 | 613 |

There are **188 distinct historical paths**. 56 are foundation-only, 101 are A5-only and 31 were changed in both. Two target-spec deltas cancel. The totals describe donor history. Integration with main and test splits will change the resulting PR size. Recalculate after each landing with `git diff --stat "$main"` and include newly added files in the comparison.

**Evidence.** In the new worktree `build_output/a5-migration/p0/docs/baseline.md` records isolated compiler builds, 552 main Python tests, the main backend CTest, all three donor CTests, 64 exact replay records and 184 producer cases. No new device measurements. Use `p0/main.sha256` from the new root and `p0/donor.sha256` from the donor root to verify frozen inputs and outputs. Main has no AutoLayout probe. The reference for unchanged Default behavior is the frozen main build, including the extra Ascend910 ND matrix alignment guards introduced by #3722. The reference for the optimizer is the final donor. Use the donor's `build_output/simple-layout/p0-20261216-090537` and `accepted` for acceptance. The harness also prints a separate historical S0 comparison.

## Reading the file plan

The CSV gives one row per historical path, the main and final blob IDs, three sets of addition/deletion counts, destination, foundation and A5 duties, manual resolutions, and line anchors from zero-context diffs. `foundation_hunks` refers to foundation lines. `a5_hunks` and `combined_hunks` refer to donor lines. A deletion uses its new-side anchor. Read each file's complete instruction across both columns once. Sections indicate responsibility within a shared file. Never replace a file wholesale just because its textual merge is clean.

| Decision | Count | Action |
|---|---:|---|
| port | 103 | Carry live behavior and tests onto main. Adapt to main interfaces. |
| edit | 37 | Integrate named hunks, including all 15 conflict paths. |
| lock | 2 | Import the final solver blobs once, then enforce identity. |
| fold | 4 | Move retained content to the named owners. Leave no standalone donor path. |
| leave | 40 | For a modified file retain main. For a donor addition omit the path. R means research only. |
| keep main | 2 | Do nothing. Both historical changes cancel. |

Thus 142 donor paths have direct destinations before splits. The 40 excluded paths account for 9,199 gross additions. Do not subtract all folded lines as savings. Keep the live parts documented in P2 and P3. See the destination table below for files outside the 188. Review the actual staged path list, allowing a no-op only when main already provides equivalent behavior with tests.

```bash
# From the clean worktree. These commands only inspect history.
main=359070f35147a05eb5cedc8c0735e88acdfcad26
anc=a354d1b2275a888db239d82555cceef314c88388
base=38d07a430f5c67ae3a0acc2865bd04e500e2e915
ref=bb1cb190c191c2feada55259ab710e82612f2f1a
git merge-base --is-ancestor "$main" HEAD
git merge-base --is-ancestor "$base" "$ref"
test "$(git merge-base "$main" "$ref")" = "$anc"
path=python/pypto/ir/pass_manager.py
git diff -W "$anc" "$base" -- "$path"
git diff -W "$base" "$ref" -- "$path"
git diff -W "$anc" "$main" -- "$path"
git diff -W "$anc" "$ref" -- "$path"
```

Regenerate the manifest and repeat P0 on a new parent if the branch is rebased or #3539 lands. Use stage-specific comparisons for debugging and the final combined diff for applying changes. Keep the real index and original worktrees intact when preparing merge previews.

## Delivery order

| Buildable boundary | Review sections and dependencies | Exit condition |
|---|---|---|
| 1 · Complete foundation | F1 representation → P1 target and loads → F2 graph and P2 objective with solver → F3 entry points and F4 runtime. These are review slices of one integrated change. | Both backend families build. All foundation checks below pass, Default controls are stable and solver blobs match the final donor. |
| 2 · Ordinary A5 handoffs | P3 follows 1. | Direct, shared and private conversion choices agree with writeback and emission. |
| 3 · Direct NZ producers | P4 follows 2. | Direct plain and padded stores, forced alternatives and unsupported cases pass. |
| 4 · MX Right | P5 follows 3. | Preserve physical and view alternatives and verify scale and lifetime semantics. |
| 5 · P6 and P7 | After all implementation boundaries. | Complete parity, controlled measurements, final bilingual documentation and independent code review. |

F sections cover the first branch. P1–P7 are expanded in [native.md](native.md). Resolve any cyclic dependency within the corresponding buildable boundary. Avoid publishing intermediate strategies lacking their input preparation or temporary pricing. If P3/P4 cannot link separately without stubs, combine those two and retain separate reviews. A failing boundary blocks subsequent integration. Rework or revert only that boundary on the clean branch. Keep every accepted control, test and rollback point. Do not rewrite the reference branches.

### F1 · Representation and backing

Start with `include/pypto/ir/type.h` and `src/ir/type.cpp`. Main uses the function-level `tensor_view_semantics::kNzBlockedAttr` for some consumers. The donor adds per-view `nz_blocked`. Logical rank five is a valid input, so rank cannot determine whether indices have already been transformed. Keep a single spelling of the legacy key. Translate a legacy stamped function at the restoration boundary, respect main's worker-dispatch validation and avoid applying the rank transformation twice. Migrate all copied views, parsers, Python bindings, stubs, print and serialization paths in the manifest together.

```cpp
// Before, rebuilding from selected fields can lose new metadata.
// After, preserve metadata in memref_utils.h, simplify and materialize_tensor_strides.
auto new_view = *tensor_view;
new_view.stride = std::move(new_stride);
new_view.valid_shape = std::move(new_valid_shape);
return new_view;
```

**Worker dispatch needs per-operand evidence.** Main `src/ir/op/type_inference.cpp:2452–2484,2514` grants the special logical HOST → blocked CHIP mapping based on a function stamp. Restoration removes that stamp. Carry `worker_dispatch` and a legacy true stamp separately through the recursion in `CollectTensorCallOperands`. At each formal tensor leaf, combine the two sources of evidence before main’s existing shape checks.

```cpp
// Before at the call site
const bool blocked_dispatch = worker_dispatch && callee.HasAttr(tensor_view_semantics::kNzBlockedAttr);
// After at the call site, pass both facts through tuples
const bool legacy_blocked = callee.GetAttr<bool>(tensor_view_semantics::kNzBlockedAttr, false);
// Inside the formal tensor case only
const bool blocked_dispatch =
    worker_dispatch && (legacy_blocked || tensor_view_semantics::IsNzBlocked(*tensor));
```

Preserve main's NZ formal, ND actual, physical shape/C0, already physical descriptor and symbolic extent checks. A physical leaf cannot grant permission to an unmarked logical rank-five sibling. Verify a true legacy stamp, its restored equivalent, false or malformed metadata, mixed tuple leaves, a row window, an existing physical argument and the corresponding ordinary-call rejection. Keep logical checks for non-worker calls. Use the main verifier suite near `tests/ut/ir/verifier/test_call_arg_layout.py:434`.

At `src/ir/serialization/{serializer,deserializer}.cpp` emit the true marker only. Absence is false before legacy restoration. Reject a blocked ND view and nonboolean annotations. Test print → parse and MessagePack round trips, mixed logical and already physical inputs, physical slicing, repeated passes, aliases with exact physical size and nonrepresentable offsets. Include packed FP4, valid shapes and target-specific pitch windows.

Share declared allocation and implicit scratch derivation between `init_memref.cpp` and extraction. Charge declared backing once, account for actual scratch lifetime, and emit the two actual SSA descriptor types when valid extents differ. Check lowered memory size against charged bytes, including declared aliases and the memory-planner controls.

### F2 · Native optimization and schedule

Keep `AutoLayoutOptions` and pass properties alongside preparation and selection entry points. The final `auto_layout_pass.cpp` extracts once, uses identity bindings from that extraction, applies custom conversion costs, then calls auto, greedy or treewidth DP. A blocked assignment must follow the existing strict or fallback behavior. Publish the versioned HOST slot descriptor only with proven choices. Preserve `UNSUPPORTED` when evidence is absent. Check rejection, unchanged fallback IR and strict writeback diagnostics.

```text
Before   Default → early BlockNzTensorViews → … → InferTileMemorySpace → InsertMxScaleAddr
After    Default keeps that sequence
Opt-in   optional early preparation → … → InferTileMemorySpace
         → AutoLayout → BlockNzTensorViews → InsertMxScaleAddr → ResolveBackendOpLayouts
```

In `src/backend/ascend/ascend_lowering_passes.cpp:33–52` apply the same three flags as the donor. Without named NZ inputs, ordinary AutoLayout keeps early blocking and AutoLayoutIntermediates uses PrepareIntermediateTensorLayouts instead. A nonempty offer defers early blocking. Final blocking follows opt-in selection. Keep main's L0 tiling order, backend verification, diagnostics and automatic buffer selection.

Trace Call and Submit through aliases, projections, wrappers and returns. Preserve Submit task IDs, dependencies, argument-to-parameter identity, and task result tuple tails. Walk all control-flow bodies and retain loop-carried layouts, execution counts, joins, pinned backings and dominance. Preserve explicit communication contexts. No injected intra-core barriers or flags. Test an ordinary call, an async submit with a dependency, a tuple result escaping through a wrapper, an opaque consumer and failure to prove ownership. Fall back conservatively when a rewrite cannot be proved.

**Deferred blocking at the L0 boundary.** Main `src/ir/transforms/auto_tile_matmul_l0_pass.cpp:839–866` uses `IsBlockedNzShape` to choose physical axes for a direct GM store. With an offered input, logical NZ may still reach this point. Audit any use of `IsBlockedNzShape` before final blocking. In the store helper, require physical provenance from a restored per-view mark or a proven true legacy stamp as well as valid blocked geometry. Where legacy evidence is unavailable and the axes are ambiguous, decline the store rewrite. Preserve isolated logical 2-D behavior and the existing physical path. Do not alter tile selection, L0 costs or the solver.

```cpp
// Before, shape alone selects axis 2. After, use the existing shape test only as geometry evidence.
const bool physical = tensor_view_semantics::IsNzBlocked(*tensor) || legacy_blocked;
if (physical && !matches_blocked_geometry) return std::nullopt;
if (!physical && matches_blocked_geometry) return std::nullopt;  // ambiguous store only
const size_t row_axis = physical ? 2 : rank - 2;
```

This is pseudocode for the direct-store guard. Obtain legacy evidence at the function boundary before descending into the helper. Check a real named-offer program with a separate logical NZ operand or destination shaped `[6,16,16,16,16]` in BF16, a true legacy blocked control and the same shape after restoration. Observe AutoTile before final blocking, assert offsets and extents survive and verify final blocking runs exactly once for the logical value. Also run Default with the original physical descriptor. Keep the offer on a valid read-only ND slot. Check the downstream consumption order in `window_externalization/common.cpp:279`, `verify_tensor_view_canonical.cpp:97`, `materialize_tensor_strides_pass.cpp:82` and `pto_ops_memory.cpp:478`. Keep geometry checks there once physical blocking has been established. Record any additional required edit as a manifest extension.

The objective minimizes repeated operator implementation prices plus the conversions actually materialized. Separate legal input and output layouts from prices. Keep existing matmul, vector, store and movement rates, the reuse horizon and all supported transformations. Compare the evaluated assignment to the locked solver on both targets and to small independently priced examples. Verify each conversion's owner, use sites, allocation and cost. See P2 for the issue component and capacity constraints.

### F3 · Compiler and JIT surface

Preserve the existing Python Default call. The opt-in example below uses a real parameter named `w`. In `python/pypto/ir/pass_manager.py:105–140,302–329` keep the immutable policy and both opt-in strategies. Thread effective backend, planner, named permissions and host world size through binding, stub, lower, compile, dump and JIT paths. Resolve the backend once for the scoped context. Preserve main's explicit verification predicate in `compile.py` and insertion after simplify in `pass_manager.py`. No new global configuration.

```python
# Existing Default call
ir.compile(program, backend_type=backend.BackendType.Ascend950)
# Opt-in input permission with reuse
policy = ir.InputLayoutPolicy(nz_inputs=("w",), reusable_tensors=("w",), expected_uses=8)
ir.compile(program, backend_type=backend.BackendType.Ascend950,
           strategy=ir.OptimizationStrategy.AutoLayout, input_layout_policy=policy)
```

**Resolve the backend before the frontend loop.** Main `pass_manager.py:265–282` creates `verify_backend_capabilities(backend)` inside the loop. The historical donor resolved the backend afterwards. Resolve explicit target → current context → main's configured fallback once before constructing any frontend verifier, and use that same instance when populating the backend passes. Keep the compile-only verification gate, disabled verification cases and the position immediately after simplify. Verify lower, normal compile, inactive backend argument with a bound context, and unsupported atomic-add dtype for Default and both opt-in strategies. Include a dead unsupported branch that simplify removes.

**One compiler identity.** Add the optional keyword-only policy in main `python/pypto/runtime/runner.py` to RunConfig and its type-checking signature, CompileOptions, and both conversion paths. Use the result of `resolve_compile_request` in `jit/decorator.py:1126,1222`. Keep the diagnostic bypass, external provenance, argument order and eager target handling. Pass the same optional field from `jit/cache.py:202` and `runtime/jit_cache.py:266` to the one shared `compile_option_identity` in `runtime/jit_cache.py:208`.

```python
# Previously the shared tuple had no loader permission. Append only for an explicit policy.
if input_layout_policy is not None:
    identity += (("input_layout_policy", (
        input_layout_policy.nz_inputs, input_layout_policy.reusable_tensors,
        input_layout_policy.expected_uses, input_layout_policy.steady_state,
    )),)
return identity
```

Do not also append to the frontend key. Keep main's ordering, dep_layouts insertion, buffer_ir_version 18 when enabled (0 otherwise), and gather_compare_scratch_version 2. Verify the exact old tuple when absent. Hold topology fixed and change only expected uses, then vary each other policy field. Compare the shared segment through both callers. In `tests/ut/runtime/test_jit_cache.py:251,281,359` and `tests/ut/jit/test_cache.py` verify both the in-process identity and persistent specialization digest from `jit/_persistent.py:79,350`. Test equal and distinct policies, diagnostics bypass and existing provenance invalidation. Leave the disk hashing implementation unchanged.

Reject a policy with Default, invalid names and nonpositive or boolean use counts. Steady-state mode requires the default use count. Offering NZ permits selection, it does not force packing. Check named permissions separately from reusability. Distinguish finite amortization from steady-state accounting. Preserve ordinary cache keys when policy is absent. Vary offers, reuse, horizon, strategy, backend and topology independently to catch cross-specialization reuse. Check matching JIT lower and compile results with implicit, one-device and multiple-device configurations.

### F4 · Artifact and loader contracts

In `auto_layout_pass.cpp` bind decisions by public HOST slot. Map them to `DistributedInputLayout` and `PreparedDistributedInput` in `python/pypto/ir/_distributed_input_layout.py:44–313` only after validation against the original and rewritten program. Preserve the logical API shape and dtype. Check blocked width, actual layout, rank ownership, external windows, names, immutability, packing permissions, logical slot mapping and world size. Carry the decision through a reload. An inherited or stale marker cannot authorize a new artifact.

| Boundary | Current main | After integration and test |
|---|---|---|
| Distributed metadata | Schema 3 ordinary, 4 external windows | Keep 3/4 readers and ordinary writers. Use 5 for selected layouts including coexistence with external windows. Reject malformed records and wrong topology. |
| Single-program dispatch | Ordinary logical arguments | Preserve unchanged shapes and byte-equivalent paths. Materialize required ND/NZ data with the artifact's C0. Keep output identities. |
| Directory replay and golden capture | Logical argument list | Prepare dispatch arguments separately and preserve reference tensors, including in-place outputs. |
| Benchmark and worker | Normal launch, ownership and copy tracking | Prepare before timed work, preserve pre-fork ownership and one resident upload per selected weight. Preserve MPI host buffers until completion. |

Use the actual contract of `_distributed_input_layout.py:129–225`. The offer targets a read-only, dense, positive static ND HOST tensor with byte-addressable data and a representable storage size. A rank-two matrix needs one device. Rank-three and rank-four inputs carry the rank axis first and require its extent to equal the device count. Preserve HOST signature checks, reject ambiguous entries, and permit an inferred write only on a nonoffered slot under the existing contract. These are loader limits. Do not turn them into global layout eligibility filters.

Schema 4 has two historical meanings. In `distributed_compiled_program.py:417–454` distinguish upstream external windows with their entry digest from earlier nonexternal layout artifacts with layout records. Test both, schema 3, schema 5, windows plus a different selected input, a stale entry digest, failed recompilation, invalid slot, and wrong world size. A selected slot must never itself designate a distributed external window.

For nonexternal legacy schema 4 require validated slot records and the applicable marker. For external schema 4 require the HOST entry digest. Assert that schema 5 with external windows rejects a digest mismatch and that a layout-only marker cannot authorize stale data. Retain `test_reload_legacy_layout_schema_four` near line 566 of the donor suite.

In `distributed_runner.py` retain main's direct-MPI and SDMA choices, compatibility checks and host lifetimes alongside snapshotting and rank-specific resident handles. Pair positive cases with stale markers, mismatched artifact metadata, a wrong rank, an unapproved layout and a copy into immutable resident storage. Require no second packing for an already prepared value. Use fixture-based CPU tests for lifetime and dispatch checks. For any actual hardware work follow P6.

### Foundation acceptance

Build fresh in the new worktree. Keep main's runtime gitlink. Reproduce P0 in a separate build directory if necessary. The default build links existing `pypto_native_objects` and exposes `pypto_native` as its alias. In the donor's optional bindings-free build define `pypto_native` as the shared target and alias `pypto_native_objects` back to it. In both configurations check include paths for runtime headers, libbacktrace and MessagePack. Avoid a second compilation of core sources. Keep new tests with assertions enabled. Exclude the experimental C++23 reference target.

```bash
source .claude/skills/testing/load-env.sh
cmake -B build -DBUILD_TESTING=ON -DPYPTO_BUILD_PYTHON_BINDINGS=ON
cmake --build build --parallel "$PYPTO_BUILD_JOBS"
cmake --build build --parallel "$PYPTO_BUILD_JOBS" --target auto_layout_solver
ctest --test-dir build --output-on-failure --no-tests=error
cmake -B build-native -DBUILD_TESTING=ON -DPYPTO_BUILD_PYTHON_BINDINGS=OFF
cmake --build build-native --parallel "$PYPTO_BUILD_JOBS"
cmake --build build-native --parallel "$PYPTO_BUILD_JOBS" --target auto_layout_solver
ctest --test-dir build-native --output-on-failure --no-tests=error
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python -m pytest -n "$PYPTO_TEST_JOBS" -ra tests/ut/ir/test_compile_pipeline.py \
  tests/ut/ir/transforms/test_pass_manager.py tests/ut/ir/transforms/test_block_nz_tensor_views.py \
  tests/ut/ir/transforms/test_expand_mixed_kernel_a5.py tests/ut/codegen/test_pto_codegen_cross_core.py
python -m pytest -n "$PYPTO_TEST_JOBS" -ra tests/ut/ir/transforms/test_auto_layout*.py \
  tests/ut/ir/verifier/test_call_arg_layout.py tests/ut/ir/test_compiled_program.py tests/ut/ir/test_distributed_compiled_program.py \
  tests/ut/runtime/test_jit_cache.py tests/ut/jit/test_cache.py tests/ut/jit/test_jit_compile_extraction.py \
  tests/ut/codegen/test_fp4_packed_gm_expand_codegen.py tests/ut/runtime/test_benchmark.py \
  tests/ut/runtime/test_distributed_worker.py tests/ut/runtime/test_prebuilt_artifact.py tests/ut/runtime/test_replay.py
python -m pytest -n "$PYPTO_TEST_JOBS" -ra tests/ut/backend/test_capability_contract.py tests/ut/ir/verifier/test_atomic_add_dtype.py tests/ut/ir/transforms/test_auto_tile_matmul_l0.py
```

Compare collected names to main and donor. Require a mapping for moved or replaced checks, including C++ tests called from main functions. A missing probe, inherited extension, zero tests or a skipped critical case fails the gate. Repeat P0 Default controls in a separate output directory. Inspect source-location differences, preserve alignment checks and track any actual semantic or code differences before continuing. Run a foundation-compatible A2/A3 and A5 sample through the normal public pipeline before P3. Full donor equality arrives at P6.

## Additional destinations outside the historical set

[Expanded CSV](destinations.csv) gives one row for each of the 12 main files and four proposed splits. These rows are separate from the historical inventory.

| File or pair | Owner | Decision |
|---|---|---|
| `src/ir/transforms/auto_tile_matmul_l0_pass.cpp` | F1–F2 | Limit the adaptation to the direct-store axis proof for deferred blocking. No new schedule. |
| `tests/ut/ir/transforms/test_auto_tile_matmul_l0.py` | F1–F2 | Named offer, logical rank five and restored legacy controls across the pass boundary. |
| `python/pypto/runtime/jit_cache.py` | F3 | Accept and encode the optional policy once in the shared identity. |
| `tests/ut/runtime/test_jit_cache.py` | F3 | Shared run-config and frontend identity parity, no-policy compatibility, disk key and bypass tests. |
| `tests/ut/backend/test_capability_contract.py` | F3 | Exercise the resolved and fallback backend for both opt-in strategies. |
| `tests/ut/ir/verifier/test_atomic_add_dtype.py` | F3 | Keep target-specific diagnostics after simplify and verification controls for the new strategies. |
| `tests/ut/ir/verifier/test_call_arg_layout.py` | F1 | Extend the existing main-only suite with per-formal worker dispatch, legacy restoration and ordinary-call controls. |
| `src/codegen/pto/pto_function_state.h` | P3 | Extend main's private state, keeping codegen header declarations and per-function reset consistent. |
| `src/ir/transforms/auto_layout/vec_pipe_storage.{h,cpp}` | P2 | Extract one internal query returning all facts listed in native.md. Keep it inline until parity if the split obscures review. |
| `tests/ut/cpp/auto_layout_a5_test.cpp` | P3–P5 | Independent A5 checks under a new assertion-enabled CTest. |
| `tests/ut/codegen/test_auto_layout_nz_producer.py` | P4 | Move added direct-store tests and their fixtures together. |
| `docs/{en,zh}/dev/passes/index.md` and `docs/{en,zh}/dev/passes/00-pass_manager.md` | F2–F3 | Add optional strategy placement, conditions and permission example. Link existing numbered 17 and 22 pages and the P7 guide once present. Default numbering stays intact. |

Keep the net source diff reviewable. Run the final complete regression and measurement protocol in [native.md](native.md) before PR assembly. No new performance result or implementation approval is implied by this planning review.
