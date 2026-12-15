# AutoLayout implementation plan for broader layout choices

**Status** — P0.1 through P2.5 implemented on `native-auto-layout-a5-calibration`. The recorded scope and evidence are below. The original proposals and source line numbers refer to `c9d561216` plus the local FP8 Right implementation. The branch retains the existing public API, pass and default strategy.

**Goal** — For each candidate, identify the operation it preserves, the target implementation that emits it, its allocation lifetime and its price. A missing measurement leaves the candidate available. Missing proof of correctness keeps the original implementation and records the reason. Keep tile sizes, loop schedules, quantization and external tensor contracts fixed. Joint AutoTileL0 planning and FIXPIPE cast fusion remain separate.

## Which findings belong in AutoLayout?

**Decision after the A5 survey.** Keep the current solver scope. AutoLayout chooses physical representations and legal implementations of a fixed logical computation. The backend defines which implementations it can emit. The survey identified no new choice that needs to enter the pass in the next revision.

| Finding | Owner and decision | Why |
| --- | --- | --- |
| A · FP8 transpose or Mat view | AutoLayout, implemented for [supported MX Right handoffs](a5-fp8-vec-to-cube-layout-design.md) | Both routes preserve the operand orientation seen by matmul and the mapping of scale groups. |
| Direct NZ producers | AutoLayout and backend, existing capability | A producer may write the chosen NZ pitch or pay for a repack. Defer the new two-input FP16 `tile.mul` variant. It saved 0.57% in Qwen `solve_tril` and required a separate destination. All three pushes remained. |
| B · Cast into FIXPIPE store | Separate epilogue optimization | Prove rounding, saturation and masked store equivalence. The transformation can remove a Vector kernel. |
| C · Share one FIFO transfer | Dropped from the AutoLayout backlog | Returning a credit after two reads changes synchronization and slot lifetime. AutoLayout can share a packed copy while charging each actual transfer. |
| D1 · Redundant zero fill | Tensor canonicalization before [tensor-to-tile conversion](../passes/13-convert_tensor_to_tile_ops.md) | A proven identity needs no cost comparison. Removing it lets existing placement choose Mat. |
| D2 · Direct GM → Mat load | Use existing placement first. Defer a solver extension. | The measured cases do not require a global memory-space decision. Revisit if both routes have a demonstrated advantage under different constraints. |
| E · Packed and contiguous scales together | PyPTO-Lib first. Defer automatic selection. | The opaque quantizer must expose a dual-output implementation. Selection would require one joint price and the lifetimes of both outputs. |

## Follow-up work after the A5 model survey

- [x] **Phase 1 — revise the operator cost interface.** The [operator pricing packages P1.0–P1.5](auto-layout-operation-costs.md#operator-pricing-architecture) passed the 64-input replay and forced-route checks. Every modeled operation declares a formula. Each implementation owns its core and private adapters. Shared conversions and actual transfers retain separate charges.
- [x] **Phase 2 — calibrate the initial producer cases.** The [FP16 FIFO study](a5-vec-to-mat-calibration.md#fp16-fifo-calibration) supports a narrow 64×144 tie-break for column add, multiply and two-reader multiply. The Qwen controls are unchanged. One trip remains unresolved.
- [ ] **After calibration — prepare the branch for review.** Refresh the counts below, scope a stacked PR against #3539 and replay the solver and generated-code checks after cleanup.

### Deferred PR cleanup

Snapshot on 2026-12-15. The first column of counts uses the pushed calibration tip `69912240a`. The second includes the tracked Phase 1 changes before Phase 2. Both use the merge base.

| Review base | Pushed | With Phase 1 | Production changes with Phase 1 (`src`, `include`, `python`) |
| --- | --- | --- | --- |
| Upstream `main` at `dc30eba1e`, merge base `a354d1b22` | 181 files, +44,897/−887 | 181 files, +46,296/−887 | +23,965/−610 |
| AutoLayout #3539 at `38d07a430` | 127 files, +24,646/−725 | 127 files, +26,138/−818 | +9,946/−660 |

- The incremental additions also include 7,231 test lines, 6,111 benchmark lines, 2,706 documentation lines and 144 other lines. Consider separating the A5 benchmark kit (4,973 lines), solver probe extensions and experimental operation profiles. The last replay changed 65 prices and no choices. Preserve regression coverage and reproducible evidence.
- The static review found no large unused subsystem. Check external API obligations for `LayoutCostModel::PlanLoad` and `ProducerCapabilities::FindImplementation` before removing either. Only tests called them in this checkout.
- Partition `extractor.cpp` (6,498 lines) and `auto_layout_pass_test.cpp` (5,904 lines) by responsibility and consolidate historical plans after recording calibration decisions.

### New evidence for input placement

On 2026-12-15, PyPTO `69912240a` and PyPTO-Lib `77d40edbc` exposed a choice earlier than AutoLayout. In `models/deepseek_v4_1_flash/vision.py`, `linear_inline` zero-fills both inputs. For the MLP weights, every 64×64 window is full. `ConvertTensorToTileOps` already chooses Vec for the load because `tile.fillpad` requires Vec. A later price change alone cannot select a missing Mat load.

```text
Original   GM → Vec → fillpad → set_validshape → NZ repack → FIFO → Mat → Right
Candidate  GM → Mat → Right
```

The table reports reductions in standalone effective time on Ascend950PR with the original output cast. Each comparison used two synthetic seeds, 12 paired blocks and an identical-binary control. Intervals are paired 95% intervals. Board compatibility reported `NOK`. These are manually exposed alternatives measured with AutoLayout enabled. Full-model speed and general numerical equivalence remain unmeasured.

| Isolated path | Change | Time in µs, original → candidate | Reduction [95% interval] |
| --- | --- | ---: | ---: |
| DeepSeek vision MLP up, 225 rows | Direct weight load | 1088.010 → 437.605 | 59.78% [59.72, 59.84] |
| DeepSeek vision MLP down, 225 rows | Direct weight load | 628.108 → 294.327 | 53.14% [53.07, 53.21] |
| GLM KDA Q projection, transposed weights | Direct weight load | 103.643 → 78.202 | 24.55% [23.53, 25.56] |
| DeepSeek pooled prefill, four queries | Direct FP8 query load | 1059.616 → 1018.896 | 3.84% [3.74, 3.95] |
| DeepSeek pooled prefill, one query | Direct FP8 query load | 2806.142 → 2740.356 | 2.34% [2.17, 2.51] |

**D1 experiment outside AutoLayout.** Before tensor-to-tile conversion, prove the incoming valid shape covers the entire tile and eliminate a redundant zero fill on a private, immutable weight slice. Check that no consumer observes changed padding metadata, backing or reads across writes. Start with GLM `linear.py:bf16_matmul` as called by `kda.py`. Removing just the weight fill reproduced both direct-load device binaries exactly. Removing just `set_validshape` reproduced the baseline. The two automatic pipe reservations each fell from 64 KiB to 16 KiB. Recompute them from remaining transfers and include Mat residency. A real reduction tail, such as `bf16_linear` using one valid K element out of 16, needs its zero fill.

**Separate the proofs.** For vision weights, prove `min(K - k0, 64) == 64` from loop bounds and divisibility. Direct loads for both inputs saved 68.37% and 61.55% on the up and down projections. The activation has a partial M tile. Preserving its live row count requires proving that invalid rows cannot affect observable results. This argument cannot justify removing padding from a partial reduction dimension.

The active FP8 query is already tile IR. Bypassing its carrier views and fill requires full query rows, bit-preserving views, unchanged scale groups and a safe GM read. Respect authored placement. A payload assembled or quantized in Vec may have no equivalent GM source. The 52.47% reduction for a direct key load plus Mat view was confined to an isolated, dormant decode helper. Active decode uses externs.

**When to reopen D2.** Look for a shared GM input with Vector and Cube readers. Compare one Vec load plus a handoff against independent Vec and Mat loads. Require a measured crossover or a case where only one route fits. For a private chain with fixed endpoints, try two operator configurations like `RhsTransposeRoute` first. If a choice removes a transfer, recompute pipe reservations per assignment. The current solver treats the mandatory reservation as fixed and could reject a feasible direct load.

**Adjacent experiments.** The original Qwen experiments saved 12.46% in `in_proj_ab` with FIXPIPE (B) and 0.54% in `solve_tril` with FIFO sharing (C). The latter changed credit ownership, unlike the separate direct NZ multiply experiment. Changing only the output store saved 3.69% and 1.17% on the vision projections. The masked Engram comparison helper saved 3.82% after the same scale-view simplification in both arms. Production Engram uses an extern. The dual-output gate quantizer saved 12.74% at 80 tokens and 2.85% at 1024 tokens on quantization plus scale unpacking alone. These whole-program comparisons cannot supply per-instruction prices.

Local evidence and reproduction files live under `build_output/layout-hpc/` and `build_output/phase4-{masked,glm,decode,routing,producer}/`. These directories are machine-local. Every physical run used TaskQueue.

## Implemented scope

| Package | Implemented and checked | Evidence and remaining limits |
| --- | --- | --- |
| P0.1 | Use separate N and K for the FP8E4M3FN MX Right Mat transpose view. Preserve both scale operands. | Same-order DeepSeek scorer cases at N=32/64/96 and K=128 saved 34.22%/58.86%/43.71% on Ascend950PR. Independent K=64 and K=256 fixtures passed exact checks. Packed FP4, other MX payloads and partial K remain outside the proof. |
| P0.2 | Match the SSA payload chain across independent work and account for the physical lifetime through the handoff. | Reordered 128×128 scorer saved 40.73% [40.65%, 40.80%] in the same-order physical comparison. Alias writes, escaping results, descriptor edits and opaque synchronization still block the rewrite. |
| P1.1 | Query transfer protocol, pitch and producer legality before attaching any price. | Legacy cases and 68 forced assignments retained their routes and lowering. Existing measurements retain their original scope. The unknown-trip multiply control found a calibration gap. |
| P1.2 | Explain eligibility, cost and capacity separately, and show the selected and emitted route. | AIC-only flags can coexist with the proved ordinary unsplit AIV handoff. AIV flags disable auto-sync across the emitted AIV function. Split and MX cases still require separate proof. |
| P1.3 | Share automatic pipe sizing with expansion and account for C2V Vec reservations once. | A proved lower bound rejects the 160×128 scorer before expansion. A modeled upper estimate is inconclusive. The final allocator still validates uncertain protocols and allocations, including split transport. |
| P2.1 | Generate both native NZ pitches for FP16 column add, with a single vector function and the same elementwise semantics. | Both direct pitches were faster than the selected repack in the measured 64×144 examples. Those static and dynamic 64-epoch loops leave schedule-sensitive pricing open. |
| P2.2 | Share one compatible native producer or repack across readers while charging each transfer. | Physical two-reader multiply and forced variants passed exact checks. Shared ranking remains analytical. Flat readers, differing execution domains and unresolved mutation remain conservative. |
| P2.3 | Share plain NZ in explicit BF16 inserts with full valid rows and a shorter aligned static width. | Compiled 64×64 storage with 48 valid columns matched the physical reference. Masked columns, padded partial sources, FP16 partial windows and partial MX K remain excluded. |
| P2.4 | Prove positive, aligned static or symbolic valid rows on one BF16 panel with full physical bounds. | Two compiled 64-epoch fixtures passed all eight exact checks. Unknown ranges, symbolic columns and shorter rows across multiple panels remain excluded. |
| P2.5 | Preserve an opted-in immutable GM matrix through dense leading singleton views, keeping the original public rank and shape. | Ranks 2–5 compiled on Ascend910 and Ascend950. Ascend950PR results were exact and the timing comparison was unresolved. Strided, non-singleton, opaque or mutable backing remains subject to the existing layout restrictions. |

See the [A5 calibration notes](a5-vec-to-mat-calibration.md) and the server archive
`build_output/accept-layout/acceptance.txt` for controls, hashes and device runs.
Each physical run used one assigned Ascend950PR. Board reports recorded
`NOK` compatibility. Model-level speed and general operator pricing still
require independent evidence. The descriptions below retain the original design
choices and proposed tests, including interfaces superseded by this implementation.

## Why start with extraction

The solver reported `optimal` on 26 captured problems, including the 512-operation GDN block. That guarantee covers the extracted choices. On the original DeepSeek V4.1 Flash pooled scorer, changing only `tile_n` excluded a faster alternative. At 128, moving independent scale work also hid the match.

| Vec payload N×K | Current code, µs | Explicit Mat view, µs | Time saved, paired 95% interval |
| --- | ---: | ---: | ---: |
| 32×128 | 2,681 | 1,764 | 34.19% [34.15%, 34.23%] |
| 64×128 | 3,066 | 1,262 | 58.83% [58.80%, 58.86%] |
| 96×128 | 2,134 | 1,202 | 43.70% [43.55%, 43.85%] |
| 128×128, reordered | 1,791 | 1,061 | 40.77% [40.66%, 40.87%] |
| 160×128 | UB overflow | UB overflow | Both require 287,648 B with a 245,760 B limit |

These are standalone effective times for 1,024 tokens and four queries per tile on one Ascend950PR. The reordered comparison includes a change of instruction order. Original-order 128×128 already produces the same binaries as the explicit view. The board reported compatibility `NOK`. Treat the results as priorities for validation. See the [FP8 Right design](a5-fp8-vec-to-cube-layout-design.md) and [operation costs](auto-layout-operation-costs.md).

## Implementation sequence

Land the following changes in order. Each stage retains a forceable baseline. In the file references below, `AL/` means `src/ir/transforms/auto_layout/`, `H/` means `include/pypto/ir/transforms/auto_layout/` and `UT/` means `tests/ut/`. Code fragments show the intended interfaces and behavior. New identifiers are proposals.

### P0.1 — Generalize FP8 Right geometry

Start with a failing rectangular regression. Change `TestMxRightTranspose` in `UT/cpp/auto_layout_pass_test.cpp:2692` to take independent N and K. Construct Vec and scratch as N×K, the result and Right as K×N, Left as M×K and RightScale as ⌈K/32⌉×N. Replace the 64×64 negative test at line 4378 with genuine exclusions. Exercise 64×64 separately because it also changes K.

Replace `RhsTransposeView` in `include/pypto/backend/ascend/ascend_layout_spec.h:154` and the exact box in `src/backend/ascend/ascend_layout_spec.cpp:544` with a route-specific query. Keep the FP16/BF16 insert classifier at line 47 separate. Before and proposed after are shown together.

```cpp
// Before
RhsTransposeView{DataType::FP8E4M3FN, 128, 128}

// Proposed API
RhsSupport CheckMxRightView(const AscendLayoutSpec& target, const ir::TileType& nk,
                            const ir::TileType& kn, const ir::Call& mx);
```

Use the existing matrix MX rules in `src/ir/op/tile_ops/matmul_mx.cpp:172–278` and the [boxed extent contract](07-boxed-tile-extents.md). For FP8 matrix MX, positive physical M, N and K must be divisible by 16, 32 and 64 respectively. These are necessary checks. Also prove support for the actual pack, unsplit FIFO, transposed Mat descriptor, Right load, scale binding, stride and transfer fields. Share predicates where possible. Keep full dense E4M3FN and the bit-preserving INT8 carrier for this step. Exercise K=64 and 256 with a separate MX fixture before enabling those families. Do not infer transfer support from a successful MX type check alone.

In `AL/extractor.cpp:2274,4684` retain the consuming MX call and use the true source and destination dimensions. In `AL/vec_to_mat_cost.cpp:345` price each pack in its own orientation. In `AL/writer.cpp:1083` verify the inferred view is K×N before binding Right. Preserve the original operands for both scales. Target lowering for a 64×128 input follows.

```python
# Before
t = pl.tile.transpose(pl.reinterpret_view(keys, pl.INT8), 0, 1)
keys_kn = pl.reinterpret_view(t, pl.FP8E4M3FN)

# After, for the selected Mat view
nk = pl.tile.move(keys, target_memory=pl.MemorySpace.Mat,
                  blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)
keys_kn = pl.tile.move(pl.tile.transpose_view(nk), target_memory=pl.MemorySpace.Right)
```

**Exit** — For N=32,64,96,128 and K=128, both routes exist and unforced selection removes the payload `TTRANS` while retaining the NZ pack. Force each route, verify scale coordinates `(k // 32, n)` and exact scores. Negative controls include Ascend910, shared intermediate, incompatible dtype, partial view and split pipe. Test invalid N=48 or K=96 at the MX validation boundary. A 160×128 allocation failure must never become a shape blacklist.

### P0.2 — Follow definitions and uses

Replace the five-statement window in `AL/extractor.cpp:4680,4907`. Index definitions, users, execution regions, alias roots and write or synchronization events once. Start at the MX Right operand and walk the bounded chain by SSA identity. Use indexed interval queries for hazards. Target O(N log N) or better for extraction. Reserve each matched operation once.

```text
Before   bitview → create → transpose → bitview → scale work → Right    missed
After    Right ← bitview ← transpose(data=bitview(keys), tmp=create)   matched
         scale work retains its original position
```

Discover the chain before building factors so that intermediate operations are never charged twice. Extend `H/extractor.h:129` and `AL/writer.cpp:1106,2075` to track exact definitions. Remove only private nodes of the selected route. Preserve all intervening work. Reject a changed source or alias, validity edit, escaping scratch, unknown effect, barrier or crossed execution region. Keep the authored sequence on rejection.

A single `private_vec_bytes` event is insufficient across a gap. Extend `H/model.h:242,455`, `AL/model.cpp:273` and `AL/solver.cpp:719–819` with per-configuration storage intervals and equality checks. The physical route keeps scratch through transpose and the destination through packing. The view route keeps the original backing through the handoff. Charge the packed buffer once. Keep the single-event shortcut for adjacent cases.

**Exit** — Independent scale work before, inside or after the chain gives the same legal options. Insert an alias write as a negative control. Force both routes with a large intervening allocation and check peak UB and unchanged statement order. A canonicalization pass that moves all transposes together would also change scheduling and liveness. Prefer local matching.

### P1.1 — Separate target capabilities from prices

After P0, use the same separation for other handoffs. In `include/pypto/backend/ascend/vec_to_mat_boundary.h:47`, `src/backend/ascend/ascend_layout_spec.cpp:47,68,430`, `AL/model.cpp:294,710` and `AL/extractor.cpp:3533`, replace repeated dtype gates with checks specific to each transfer, pitch and producer. Derive panel width from bytes per element for whole-byte payloads. Keep explicit insert, unsplit FIFO, split FIFO, gather, padded pitch and direct store checks independent. Packed FP4 and scale carriers need their own address proofs.

```cpp
// Before, one native insertion family
constexpr int64_t kPanelCols = 16;

// Proposed, after validating the specific instruction and whole-byte payload
const int64_t panel_cols = 32 / dtype.GetByte();
const auto legal = EnumerateSupportedRoutes(site);
const auto prices = PriceVecToMatRoutes(model, site, legal);
```

Preserve existing legal route enumeration when evidence runs out. Keep analytical prices, profile provenance and tie preferences distinct in `AL/vec_to_mat_cost.{h,cpp}` and `AL/operation_prices.cpp:236,455`. Freeze prices only after resolving aliases, recording shared copies and finalizing legal layouts. Count each producer, local conversion and actual transfer once.

**Exit** — `tests/benchmarks/a5_vec_to_mat/producer_sweep.py:42` should expose the same four packed choices for 64×64 FP16 column multiply at 15, 16, 64, 65 and unknown trips. Today only 16 and 64 choose padded register stores. Repeat at widths 144 and 160. Removing a profile must change only price provenance or ranking. Measure boundary cases before changing the fit. Retain uncertainty on a tie. No whole-kernel timing becomes an instruction price.

### P1.2 — Explain missing choices and localize exclusions

Use a small internal rejection enum from P0.1. Extend `H/model.h:480`, `AL/extractor.cpp:2190,2338,3533`, `AL/auto_layout_pass.cpp:106` and `tests/benchmarks/auto_layout_solver.cpp:407,475` with optional, deterministic diagnostics keyed by call site and recipe. Include unsupported sites before factor creation and report the first failed proof. Preserve existing TSV columns by adding a separate probe mode. Example proposed output follows.

```text
Before  unavailable   No solver configuration for this route at the site
After   mat-view      excluded    source_alias_written
        register-nz   legal       analytical_price    outside_profile
        mat-view      selected    emitted             transpose_view
```

Verify emission separately before reporting `emitted`. Replace function-wide manual flag and pipe exclusions only where dependency and ownership analysis proves an independent region. A flag touching the handoff, a shared pipe ID or unresolved ordering keeps the conservative fallback. Keep whole-program fallback if a failed component shares a GM representation with another component and the combined assignment cannot be revalidated.

**Exit** — A two-region test changes only the unrelated region's flag. The eligible region keeps its choices. A conflicting flag blocks the affected recipe. Snapshot diagnostic reasons for a missing proof, a price miss, a capacity conflict and an ordinary cost loss.

### P1.3 — Share pipe storage accounting with mixed lowering

The 160×128 solver assignment passed writeback. Later `ExpandMixedKernel` reserved 163,840 B in Vec for the C2V ring. Factor the sizing logic out of `src/ir/transforms/utils/cross_core_pipe.cpp:427–536` into a pure helper declared in `include/pypto/ir/transforms/utils/cross_core_pipe.h:115`. Use it at `src/ir/transforms/expand_mixed_kernel_pass.cpp:2970` via `BuildAutomaticPipeSetup`, and from `AL/extractor.cpp:2370` with predicted physical transfers. Respect the common slot size, directions, actual depth, explicit reservations and backend overrides.

```text
Before  solver writeback ok → reserve_buffer(size=163840) → allocator overflow
After   C2V 81920 × 2 → Vec budget 245760 − 163840 = 81920 B before live tiles
        V2C storage → Mat budget, never deducted a second time from Vec
```

Extend `H/model.h:455` and `AL/solver.cpp:719,3158`. Charge fixed reservations once per pipe. Recompute assignment-dependent maxima across shared slots during capacity checks. Include alias lifetimes and private intervals from P0.2. Distinguish proven overflow from an unknown estimate. Retry alternatives on a proven conflict, preserve the baseline when prediction is uncertain and leave final allocation authoritative. A failed search budget is inconclusive.

**Exit** — Compare predicted reservations to actual IR for 128 and 160, default and overridden depth, one-way and bidirectional pipes, and explicitly reserved storage. Check a near-limit case where a cheaper choice overflows and another fits. When both overflow, report the shared cause without changing depth or tiling.

### P2 — Extend coverage one proof at a time

Start after diagnostics and resource checks. Each row is a separate change with a positive and negative control.

| Change and location | Current restriction → proposed proof | Acceptance case |
| --- | --- | --- |
| Producer implementations, `AL/nz_register_producer.h:96`, `AL/nz_register_producer.cpp:608,823` | Native cast and column multiply whitelist → add one lowering at a time with exact dtype, lane mapping, mask, rounding and saturation | Full-panel write covers every element once. Partial mask or changed rounding keeps native producer |
| Shared use, `AL/nz_register_producer.cpp:733`, `AL/extractor.cpp:3600`, `AL/writer.cpp:2075` | One reader → prove common physical representation and lifetime for each consumer | Two compatible consumers share one packed value and pay two transfers. A flat reader keeps its backing or pays a legal copy |
| Valid windows, `AL/extractor.cpp:2892,3559`, `AL/model.cpp:710` | Full physical tile only → prove valid extents, padding, scale groups and transfer coverage | Full aligned storage with a shorter valid N matches reference. A changed K group count or alias validity edit blocks the route |
| Symbolic sizes, `AL/extractor.cpp:387,462,2808,3261` | Static shape or fallback → prove divisibility, bounds and worst-case storage separately from expected trips | Bounded N=32×q with 1≤q≤4 and supported lowering. Unknown upper bound retains current layout |
| Rank and views, `AL/extractor.cpp:588,3205`, `AL/model.cpp:216` | Rank-two Vec and restricted GM ranks → prove a contiguous, stride-preserving matrix projection | Dense leading singleton maps to the same addresses. Strided batch, opaque alias or external layout change stays pinned |

## Verification and completion

Use the following checks for each change. The proposed benchmark driver is the only new test file. Keep existing interfaces and index entries in sync with both language versions of the [calibration notes](a5-vec-to-mat-calibration.md).

1. **Regression tests.** Extend `UT/cpp/backend_extension_test.cpp` for target support, `UT/cpp/auto_layout_pass_test.cpp:2692` for extraction and emitted route, and `UT/cpp/auto_layout_solver_test.cpp:1228–1261` for capacity and shared charges. Extend `UT/ir/transforms/test_auto_layout_vector.py:237` for permutations and mutations, `test_expand_mixed_kernel_a5.py:896` for actual pipe setup and `test_auto_layout_storage.py` for ownership and projections.
2. **Build locally.** Use the current checkout, pinned runtime and a matching toolchain. Run these checks off-card.

   ```bash
   source .claude/skills/testing/load-env.sh
   cmake --build build --parallel "$PYPTO_BUILD_JOBS" --target pypto_core auto_layout_solver \
     pypto_auto_layout_pass_test pypto_auto_layout_solver_test pypto_backend_extension_test
   ctest --test-dir build --parallel "$PYPTO_TEST_JOBS" --output-on-failure \
     -R 'pypto_(auto_layout_(pass|solver)|backend_extension)_test'
   export PYTHONPATH="$PWD/python:$PWD/runtime:$PWD/runtime/python:$PWD:$PYTHONPATH"
   python -m pytest -n "$PYPTO_TEST_JOBS" -q tests/ut/ir/transforms/test_auto_layout_vector.py \
     tests/ut/ir/transforms/test_expand_mixed_kernel_a5.py tests/ut/ir/transforms/test_auto_layout_storage.py
   ```

3. **Replay.** Add `tests/benchmarks/a5_vec_to_mat/mx_right.py` in P0.1. Reuse `onboard/emit.py` for compilation patterns. Import the original `_prefill_index_scores` from PyPTO-Lib `77d40edbc` for the unforced arm. Include an independent-scale permutation and a separate rectangular MX fixture. Capture pre-pass IR and use the existing probe as follows, with `site` taken from the listing.

   ```bash
   solver=build/tests/ut/cpp/auto_layout_solver
   "$solver" list-vec-to-mat before.msgpack
   "$solver" force-vec-to-mat-sites before.msgpack physical.msgpack "$site=vec-transpose"
   "$solver" force-vec-to-mat-sites before.msgpack view.msgpack "$site=mat-view"
   ```

4. **Validate on hardware.** Audit IR, generated AIV/AIC, scale operands, packing, binary hashes and allocation peaks first. Use only TaskQueue on the shared server, one automatically assigned device and the queue-provided logical ID. Keep its visibility settings intact. Run Ascend950 ONBOARD with the PYPTO planner. Record compiler, loaded extension, toolchain and board versions. The driver compiles one comparison arm per process. The server acceptance archive records the TaskQueue commands and timing protocol.

   ```bash
   python tests/benchmarks/a5_vec_to_mat/mx_right.py build_output/mx_right/auto \
     --solver "$solver" --n 64 --k 128
   ```

5. **Compare.** Require exact FP32 scores, including masks, against an independent CPU oracle using nonuniform E8M0 scales and shuffled pages. Compare unforced and both forced binaries. Time distinct binaries, interleaving an identical control. For two fresh seeds use six balanced blocks each, 10 warmups and 25 timed dispatches per arm. Report selected time divided by fastest measured time, paired 95% intervals and the symmetric noise band from the baseline-repeat interval. Treat unresolved differences as ties. Investigate any resolved loss before enabling a preference.
6. **Guard existing routes.** Replay the 26 inputs plus Qwen `wy_fast`, `chunk_o`, `chunk_h`, MTP and an Ascend910 control. Compare legal choices, selected code, peak storage, compile time, evaluated moves and solver fallback. Keep the 64-layout mask, 65,535 configurations per op, width 8, 100,000 evaluation and bag-state limits and three capacity retries under observation. Change a bound only with a reproducer. Never silently drop legal choices to fit a limit.

**Done** — Every restriction in the audit has a positive witness and nearest negative control, or a documented missing proof and a reproducible exclusion. Preserve necessary semantic, hardware, storage and ABI constraints. Record outstanding unsupported cases explicitly. Review each change before widening the next family.
