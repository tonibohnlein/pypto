# Native target, optimization and verification details

[Full plan](plan.md) · [Every source path](files.md) · [Conflict guide](conflicts.md)

P1 and P2 are internal review sections of the foundation integration. Both ship in the first buildable boundary with F1–F4. Here “base” denotes the historical foundation, “main” the new parent and unqualified line references the final donor. Never instantiate the embedded foundation specification or its solver on main. All commands are future instructions. Set the four shell revision variables from plan.md first.

### P1 · Target, compile context and loads

Port singleton alias detection and writeback together. `extractor.h:55` declares `detail::IsDenseSingletonMatrixView`, `extractor.cpp:1426,6209` handles the alias proof and `writer.cpp:1189` rewrites the matching NZ metadata. Include their root permission and shape propagation callers. Verify that a non-unit projection remains unsupported.

Introduce the standalone extension directly. Preserve main’s `ascend_target_spec.h` and `ascend_target_spec.cpp`. Register the new extension in both 910 and 950. Land the entire backend layout contract together. Its header imports `vec_to_mat_handoff.h`. Its implementation at lines 343 and 360 needs `MatFifoView` from `ascend_cross_core_plan.cpp:83` and `IsProvableBoundedExtent` from `scalar_offset_facts.cpp`. Move those definitions, declarations, and `vec_to_mat_boundary.h` in P1. Bring `src/ir/type.cpp:143–163` and `l0c_footprint.h:63–89` forward together. The new backend extension test at 431–439 constructs padded FP16 and would fail under the old descriptor checks. Confirm invalid offsets remain rejected. Leave the uncalled `Protocol()` accessor out. No new route is activated by registering a predicate.

```cpp
// Old readers use the layout embedded in AscendTargetSpec (base model.cpp:293).
// New registration in 950/backend_950.cpp:55, analogous in 910.
RegisterExtension(&GetAscend950LayoutSpec());
// New model.cpp:364–366. Keep the existing memory and L0 providers.
const auto& layout = target.RequireExtension<backend::AscendLayoutSpec>();
const auto& memory = target.RequireExtension<backend::AscendTargetSpec>().memory;
```

Update `block_nz_tensor_views_pass.cpp:720`, load windows, singleton projection, context inheritance, backend names, Python JIT, compiler, bindings and stubs together. Use the same target for pricing, lowering and codegen, including context restoration and the existing default. Migrate the non-load target readers too. In base `extractor.cpp:356,887,2402,2990,4518` replace `backend_type` and `TargetArch()` decisions with bound target and extension capabilities. Update base `model.cpp:275–317,500,547,663` and both C++ suites atomically. Keep the fallback in donor `extractor.cpp:6256–6259` when the model has no explicit target.

```cpp
// Before in base auto_layout_pass_test.cpp:294
options.cost_model.backend_type = backend;
// After in donor auto_layout_pass_test.cpp:1071
options.cost_model.SetBackend(*pypto::backend::GetBackendInstance(backend));
// Strided subview gate in donor extractor.cpp:2977
if (strided && !model_.SupportsStridedVecRelayout()) node.admissible_layouts = {node.current_layout};
```

Use the new addressing query for legal load choices and unit-test the pure price computation. Review the issue-sensitive extraction and sanitation together with P2. No intermediate price implementation is needed. A supported addressing mode must exist before a price can be considered.

```cpp
// Replace the donor convenience call a2.PlanLoad(...) in auto_layout_solver_test.cpp:164.
// Production sequence from extractor.cpp:3733–3744. Test the transfer and price independently.
const auto addressing = a2.ResolveLoadAddressing(gm, mat, al::LayoutSpec::NZ(),
                                                 al::LayoutSpec::FractalNZ(), window);
assert(addressing);
const auto price = a2.EstimateLoadPrice(gm, mat, al::LayoutSpec::NZ(), addressing->nz);
```

Check negative addressing paths before dereferencing. Preserve the opt-in strategy and existing Python call forms. This changes the C++ model interface in the feature branch. Document the removed field, architecture-string lookup and replaced load helpers, and check all downstream users before landing. Omit the donor-only `LoadPlan` result type and `PlanLoad` wrapper once all six calls in the solver test have moved. Run backend extension, compile-pipeline, load price, packed FP4, storage projection and wide-parent pitch tests on both targets. Check that the legacy default compilation still resolves the same target.

### P2 · Problem representation, storage and the existing solver

**Issue pricing is atomic.** In P2 switch extracted configs and sanitized load prices, objective evaluation (`model.cpp:952–954`), and the locked solver (`solver.cpp:2542`) together. The base `solver.cpp:2265` and `model.cpp:814` both scale the full price by the effective invocation count. Keep both sides in sync throughout.

```cpp
// Before
cost_mult * cfg.op_cost_cycles
// After, both consumers call cfg.RepeatedCost(invocations, effective_invocations).
effective_invocations * op_cost_cycles +
    (static_cast<double>(invocations) - effective_invocations) * issue_cycles
```

Keep `auto_layout_solver_test.cpp:166–171` in P2. With two invocations, 1.3 effective invocations and 31 extra bursts at 3 cycles, both consumers must charge all 186 issue cycles. Scaling the issue component by 1.3 would undercharge by 65.1 cycles. No intermediate commit may expose partial issue accounting.

Carry all model declarations, definitions and initializers reached by the pinned solver in one atomic change, including shared demand, mode compatibility, source slots, RHS route, region lifetimes and peak reporting. Provide neutral defaults until P3–P5 emit these configurations. Move required analytical helpers forward with their callers if a link dependency requires it. Keep `preferred_shared_repack` and all fields read by the solver. Preserve base operation behavior, shared copies, private adapters, Vec accounting, pipe reservations and P1 descriptor invariants. Port the basic parity probe here.

```bash
# In the existing clean worktree during the first integration, once in P2.
git restore --source="$ref" --staged --worktree -- src/ir/transforms/auto_layout/solver.cpp include/pypto/ir/transforms/auto_layout/solver.h
# Repeat the following gate after every subsequent package.
git diff --exit-code "$ref" -- src/ir/transforms/auto_layout/solver.cpp include/pypto/ir/transforms/auto_layout/solver.h
git diff --cached --exit-code "$ref" -- src/ir/transforms/auto_layout/solver.cpp include/pypto/ir/transforms/auto_layout/solver.h
```

Both files are new on main. They contain 3,691 donor lines including a +369/−59 delta over the foundation. Preserving the donor carries the existing treewidth DP, compatibility and capacity machinery without a single new edit. Using the intermediate foundation version would lose the validated behavior. If exact transfer becomes incompatible, stop and resolve the surrounding interface. No edits to either solver file.

In `extractor.cpp` keep `RecordVecMemoryRegion`, ordering and IR traversal with extraction. Isolate the pure storage calculation behind the existing facts/result boundary around lines 2225–2432 and its caller near 2674. Preserve alias identity, ring depth, explicit reservations, storage lifetime and single accounting for joined slots. Keep unsupported or unknown cases conservative. Return all facts consumed at `extractor.cpp:2673–2730` in one scan. A storage-only return would lose cast overlap and pop alias information.

```cpp
// New internal vec_pipe_storage.h. Before, ModelPipeStorage inspects the visitor directly.
struct VecPipeAnalysis {
  VecMemoryRegion::PipeStorage storage;
  std::vector<VarPtr> popped_vec;
  std::vector<VarPtr> allocated_vec;
  std::vector<AssignStmtPtr> casts;
};
VecPipeAnalysis AnalyzeVecPipeStorage(const FunctionPtr& function, const backend::Backend& target);
// New caller in ModelPipeStorage, followed by the existing alias and mandatory-byte updates.
const auto facts = AnalyzeVecPipeStorage(function, *backend_);
auto& pipe = vec_memory_.pipe_storage;
pipe = facts.storage;
pipe.mandatory_vec_bytes = pipe.vec_bytes;
```

Run `VecPipeFacts::Analyze` once, resolve storage with those facts, then move the three vectors to the result. Keep the popped-backing exclusion, planner guard, tile reads, alias rules and widening-cast overlap in the extractor. Test all three with and without a ring. No duplicate IR walk. Verify small exact objectives against the independent brute-force oracle, DP/greedy modes, fanout, peak bytes, infeasibility, repair and tied assignments.

**Live calculations inside excluded files.** Move `ForEachPrivateAdapter` and `PricePrivateVecAdapters` from `operation_prices.cpp:234–258` to the extractor's internal namespace. Remove the callback's `OperationCostOwner` and diagnostic slot arguments, including both enum references. Keep input slot indexing. With one caller the two walks can be inlined as follows inside the configuration loop.

```cpp
auto charge = [&](const ValueNode& value, const LayoutSpec& target) {
  cfg.op_cost_cycles += instance.cost_model.EstimateVecAdapterCost(value, target);
};
if (cfg.local_vec_load_layout) charge(instance.values.at(op.output), cfg.output_layout);
for (const auto& [slot, target] : cfg.local_vec_conversions)
  charge(instance.values.at(op.inputs.at(slot)), target);
```

Move its final price invariants at 417–428 with them. Remove optional diagnostic parameters from sanitation while preserving declared load prices and all recomputations. Keep validity mutation handling including `tile.set_validshape` near `extractor.cpp:2860`.

```cpp
// extractor.cpp:5971–5980 currently passes a diagnostic side table to sanitize and freeze.
// Proposed final order, retaining all work that changes or checks the optimization problem.
SanitizeInstanceInvariants(instance, declared_prices);
FinalizeNativeFifoWriters(instance, native_fifo_writers);
PricePrivateVecAdapters(instance);
CheckFinitePrices(instance);  // finite totals and issue, 0 <= issue <= total
```

P2 and P3 run sanitation → private adapters → finite checks. Add `FinalizeNativeFifoWriters` only in P4 before the adapter walk. The ordinary FIFO transfer in P3 has no dependency on producer recipes. Do not charge a private conversion again as a shared copy. Keep the ordinary adapter and fallback regressions even though the shadow TSV disappears.

### P3 · Vec → Cube handoffs as ordinary choices

Exclude every reference to producer capabilities and plans from P3, including function parameters, `EstimateOutlinedVecToMatStores` and discovery or materialization calls. Passing a null plan still creates link dependencies. Land `vec_to_mat_cost.{h,cpp}`, the extractor's non-register handoff routes, conversions, writer, selected-source attributes, alias remapping, parser, mixed expansion, explicit AIV repair and PTO emission together. Add `NeedsFallbackHandoffRepack` and `EstimateFallbackHandoffCost` from `operation_prices.cpp:202–222` to the internal cost pair, preserving the exact predicates. Charge the Mat transfer, any needed plain pack, and the extra move if the destination is beyond Mat. Keep validity, manual synchronization, offsets, panel count and backing checks even when a selection already exists.

| Contract | Before selection | After writeback and test |
|---|---|---|
| Explicit AIV insert | Prove source, destination, offset and valid window. | A supported direct source or a legal materialized copy reaches TINSERT. Test bounded partial and unknown windows. |
| Unsplit FIFO | Check effective Mat view and slot. | Selected push and consumer agree on the actual slot. Reject stale attributes. |
| Split FIFO | Derive the joined slot, ownership and extent from both halves. | Preserve slot geometry, reserved bytes and authored fallback. |
| Split gather | Check per-participant sources and collective destination. | Verify both pitches when legal and fail closed on unsupported geometry. |

```text
Before  producer(flat) → fixed handoff
After   producer(flat) → direct eligible transfer
                     ↘ shared or private conversion(NZ plain or padded) → eligible transfers
P4      producer(NZ plain or padded) → compatible transfers
```

Each selected operator pays its implementation cost. Each physical conversion is priced once per materialization and has a live allocation. Each consumer pays for its transfer. A shared representation must serve every reader that selects it. For a 64×64 BF16 full tile the two UB payloads are 8,192 and 8,320 bytes before allocator alignment, four 16-column panels and 32 extra bytes per panel. Check allocation rounding separately. Use the hardware footprint function for other element widths. Test a binding UB limit, disagreeing readers, a private adapter, an unsupported direct edge and a forced legal alternative. Compare selected site, written IR, emitted helper and machine compilation. Never infer eligibility from a benchmark winner.

### P4 · Direct producer writes

Port `NativeFifoWriter`, `FinalizeNativeFifoWriters`, their call, `EstimateOutlinedVecToMatStores`, `FindNzRegisterProducers` (`extractor.cpp:2526,4048,5933,5978,6268`) and `MaterializeNzRegisterProducer` (`writer.cpp:485–529`) in this package. Port `nz_register_producer.{h,cpp}` with register op checks, grouped extraction, writer and actual emitted-store tests. Keep producer identity, dominance, whole-tile and single-use proofs where required, shared-reader grouping, no intervening writes, backing, predicates, affine coverage and store counts. Preserve the ordered capability list. `QueryProducerCapabilities` at line 1419 constructs it and `extractor.cpp:3991` iterates it. Removing the list as if it only served tests would change production extraction.

```cpp
// Before, handoff candidates stop at flat or repacked sources.
// After, inside the eligible capability and force guard in extractor.cpp.
for (const auto& impl : cap->implementations) {
  if (force && force->source != impl.output_layout) continue;
  if (!accepts(*impl.output_type)) continue;
  routes.push_back({Kind::Register, impl.output_layout});
}
```

Exercise native tile, 2D outlined VF, flat cast and dense hardware-loop recipes. Check one legal pitch, both, neither, an escaping alias, manual flags, multiple consumers and a wide broadcast multiply. Validate an actual register store to the chosen backing, padding stride and absence of a redundant repack on the direct arm. Keep generated VF plus repack available. Emit only chosen helpers. No shape allowlist, kernel name or measured crossover in eligibility. Dtype and alignment checks must correspond to an actual lowering, ABI or storage constraint.

### P5 · MX Right view

Carry the FP8 E4M3FN path guarded by `CheckMxRightTransposeView` in `ascend_layout_spec.cpp:50`. Port extraction, pricing, transpose lifetime population and writer together. The solver already understands the two configurations in P2.

```text
Physical    Vec transpose → transfer → Right → MX consumer
Alternative compatible source → Mat → transposed Right view → same MX consumer
```

Prove payload layout, dimensions, consumer, scale pairing, complete source validity, storage, ownership and target support. Charge the physical transpose only on that arm. Preserve the original on failed proof. Test mutation, aliases, mixed readers, unsupported targets, mismatched scales, FP4 classification and forced physical versus view. Run staged MX with independent numerics under both strategies. Keep the adapted one-group MX control distinct from the original unsupported stride case.

### Internal split details (see the full destination table in plan.md)

| New clean path | Package | Source and integration |
|---|---|---|
| `src/ir/transforms/auto_layout/vec_pipe_storage.h` | P2 | Internal `AnalyzeVecPipeStorage` declaration and `VecPipeAnalysis` result from P2. |
| `src/ir/transforms/auto_layout/vec_pipe_storage.cpp` | P2 | Move `VecPipeFacts` and `ResolveVecPipeStorage` together. Keep traversal private. Register in root CMake. |
| `tests/ut/cpp/auto_layout_a5_test.cpp` | P3–P5 | Move independent added A5 cases out of `auto_layout_pass_test.cpp`. Register `pypto_auto_layout_a5_test` with its own main, `pypto_native`, `-UNDEBUG` and add_test in `tests/ut/cpp/CMakeLists.txt`. Keep coupled fixtures with their original tests unless moved together. |
| `tests/ut/codegen/test_auto_layout_nz_producer.py` | P4 | Move self-contained new cases and their fixtures from `test_reg_extended_codegen.py`. Preserve existing tests, markers, dependencies and discovery. |

Use a test-name ledger before and after splitting. Require a matching case or a documented, equivalent assertion for each moved test. Keep helper-dependent tests in place if a split would duplicate their fixture. Avoid splitting the 1,567-line producer implementation while changing semantics elsewhere. Extract additional files later only with a concrete seam and parity evidence.

### P6 · Parity and validation

**Probe contract.** Preserve all base commands. Keep donor `--backend`, `--dump-parity`, `--solver-mode`, `--time-parity`, `--write-priced-ir`, `--vec-capacity-bytes`, `--dump-costs`, `explain-vec-to-mat`, `explain-vec-pipe`, `list-vec-to-mat`, `force-vec-to-mat`, `force-vec-to-mat-sites` and `price-vec-to-mat-sites`, plus modes used by retained callers. Inventory consumers before trimming. Replace `--dump-operation-costs`, `--shadow-operation-costs` and `--apply-comparable-operation-costs` checks in `test_auto_layout_vector.py` around 172, 511 and 930 with direct price, adapter, feasibility and deterministic selection assertions. Keep the store price assertion `512 + 65536 / 192`, the load-plus-transpose assertion and both private conversion ownership checks, even after removing diagnostic calls. Preserve finite-price rejection, exact shared/private totals and forced versus emitted checks in C++ and Python. Drop profile registry, generator, snapshot, reference target, diagnostics and dormant switches together. Retain the base native opcode lookup. Check all retained callers for orphan symbols. Do not add a stub that silently accepts obsolete flags.

**Off-card gate.** From each worktree, load its testing environment and build separately. Add the new A5 target from P3. Never copy extensions or build products between worktrees.

```bash
source .claude/skills/testing/load-env.sh
cmake -B build -DBUILD_TESTING=ON -DPYPTO_BUILD_PYTHON_BINDINGS=ON
cmake --build build --parallel "$PYPTO_BUILD_JOBS"
cmake --build build --parallel "$PYPTO_BUILD_JOBS" --target auto_layout_solver pypto_auto_layout_solver_test pypto_auto_layout_pass_test pypto_backend_extension_test
ctest --test-dir build -R 'pypto_(auto_layout_.*|backend_extension)_test' --output-on-failure
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python -m pytest -n "$PYPTO_TEST_JOBS" tests/ut/ir/transforms/test_auto_layout*.py tests/ut/ir/transforms/test_expand_mixed_kernel_a5.py tests/ut/codegen/test_auto_layout*.py
python -m pytest tests/ut/ -n "$PYPTO_TEST_JOBS"
python tests/lint/check_backend_boundaries.py
python tests/lint/check_docs_en_zh_parity.py
python tests/lint/check_docs_nav.py
```

Check actual discovered CTest names, Python collection and skips. Run the full manifest UT list and downstream codegen including PTOAS. Use each package's subset before the full run. Resolve any imports from another checkout first.

**Replay.** Use donor-relative `build_output/phase2-producer/review/replay/inputs.sha256`, `build_output/simple-layout/accepted/summary.tsv` and scripts under `build_output/simple-layout/tests/benchmarks/`. In the donor, verify SHA256s and freeze absolute input names. Drive each worktree's own probe from its own environment to a new output directory. Do not source donor setup scripts inside the clean tree. Adapt the replay, sweep, many-reader and codegen drivers in a separate local harness under `build_output/.../tests/benchmarks/` with explicit inputs and probe paths. Use ordinary pricing in both arms.

```bash
# For each capture, with distinct output directories and backend a5 or a2a3 from the frozen table.
"$solver" "$capture" --backend "$arch" --dump-parity --write-priced-ir "$out/after.msgpack" > "$out/all.tsv"
```

Compare the fresh donor with the archived accepted record, then the candidate against that donor. Compare summary fields 1–6 with paths normalized, excluding elapsed time. Check candidates, edges and prices, selections, feasibility, capacities, peaks, issue diagnostics, post-pass IR and emitted code. Investigate any digest change with structural IR and code diffs. Never normalize away flags, offsets, pitch or route. Expect 64 captures (62 A5, two A2/A3), 63 optimal auto solutions and the same blocked pipe case. Run `sweep.sh` and `many.sh` equivalents for 168 single-reader and 16 multi-reader cases, FP16/BF16, add/mul, dynamic and boundary extents, fanouts 2–5. Compare force success and rejection, emitted caller and vector helpers, feasible alternatives and UB costs. Fail on a lost candidate even if the winner matches.

**Hardware gate for the future migration.** Preserve the donor's `build_output/lib-benchmark/reproduction.txt`, `inputs.json`, `comparisons.csv`, per-case JSON, generated hashes, seeds, corrected BF16 qk_norm_gate and heap variants. Use the donor's `tests/benchmarks/a5_vec_to_mat/lib_coverage.py` and CSV externally for both metrics. Rebuild all arms from their own trees. Freeze clean AutoLayout versus clean Default, donor AutoLayout, and applicable forced controls. Distinguish the historical prior compiler from the pinned donor. Compare only within the same job, handle policy, input and physical card. If identifiers or CLI differ adapt the external driver and retain the original comparator names and results separately.

All hardware activity, including device inspection and system tests, runs through TaskQueue. Prepare builds and data off-card. The example below assumes Ascend950 ONBOARD and PyPTO memory planning.

```bash
task-submit --device auto --device-num 1 --max-time 3600 --timeout 0 --run 'python -m pytest -v --platform a5 --memory-planner pypto --device "$TASK_DEVICE" tests/st/runtime/ops/test_quantized_matmul_mx.py::TestQuantizedMatmulMx::test_gm'
```

Require both strategy variants to execute and pass with zero skips. Do not enable the inner `--execute-via-task-submit` option. Use logical `TASK_DEVICE` (0). Never set or unset `ASCEND_RT_VISIBLE_DEVICES`, nest queue submissions or invoke `npu-lock`. Queue wrappers already submit. Split long suites into jobs of at most one hour. Record actual physical model, SDK, firmware, extension, runtime, toolchain and any compatibility warning. Keep main runtime `126c565d86c06f91279b65dc96a92e0b30f4d15a` and ISA `b226bae3f4908b808f460882563df14c4d11b01f` in the clean checkout. The donor pins runtime `9302b0346dfc7fcbe209c5ec5f00b045b36cfb50` and ISA `01439aa71c1affc1751d60efa55324978bcfc533`. Use PyPTO-Lib `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f`. Check assembler compatibility with both pins before launching. Use a common compatible execution stack to isolate compiler effects. If stacks differ, separate the results, identify the confound and withhold compiler-only performance attribution. The reference environment used Ascend950PR, CANN 9.3.0-beta.1 and firmware 9.2.0.103.201. Flag environment drift before interpreting timing.

Reproduce 26 primary cases plus six follow-ups (three pitch, two length, one heap), 65 historical comparisons across 129 arms, plus the direct clean/donor checks. Use 10 warmup launches and balanced orders per seed, 12 timed launches per arm per block and the prescribed 10/12/16 blocks per case. Validate all outputs against independent references and equivalent peers first. Preserve effective and wall measurements, per-block medians, paired Student t 95% intervals on `100 × (baseline − candidate) / baseline` per block and a symmetric band at least 1% wide per side and covering the identical-arm interval. Keep the direct donor comparison in a separate, balanced set of blocks so it cannot disturb arm positions in the historical suite. Treat the direct result as noninferior only if the lower interval bound is above the negative band edge, or verified executable identity establishes parity. Save selected/fastest ratios alongside the raw results. Report an interval crossing a band edge as unresolved. A tiny difference between point estimates such as 40.77% and 40.76% is inconclusive.

Use `lib_coverage.csv` format for the candidate, with fields `run,case,arm,same_as_auto,effective_us,device_wall_us` and one sequence of block medians for each metric. `comparisons.csv` contains summaries and cannot substitute for these observations. Derive identity from the full caller and in-core hashes, with output equality checked separately. From the donor root run both checks on the newly exported, absolute-path candidate file.

```bash
python tests/benchmarks/a5_vec_to_mat/lib_coverage.py "$candidate_csv" --metric effective_us
python tests/benchmarks/a5_vec_to_mat/lib_coverage.py "$candidate_csv" --metric device_wall_us
```

The donor primary ledger has 12 faster, 11 identical and three unresolved versus Default. Track every case, including the five DeepSeek FP8 indexers, Qwen wy_fast, chunk_o, GDN layer/block, GLM KDA and ViT projections. Require numerical parity and unchanged coverage. Investigate every missing gain, new slowdown or wide direct interval before signoff. Exact executable identity plus validated outputs is stronger evidence of parity than timing noise. Record any genuinely unresolved case explicitly. No full-model speed claim.

### P7 · PR assembly

Condense current analytical formulas, backend constraints, conversion sharing, UB examples, probe commands and evidence into the bilingual `auto-layout-operation-costs.md` guide. Fold in the MX design's live restrictions. Link the pinned research revision for the measurement chronology. Update both indexes and navigation. Remove links to absent research documents. Check the manifest against the final tree, including excluded M paths, new paths, solver blobs, clean status, lint, collected tests, numerical gates and per-case timings. Submit the resulting diff for independent compiler and architecture review. Report any deviations and resolve them before publishing. Keep calibration reproducible as a separate reference.
