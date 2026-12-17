# Consolidating FIXPIPE cast folding and testing the next A5 opportunities

Proposal for `a5-fixpipe-quantization`, 2026-12-17. The baseline is PyPTO
`8c4c21184` plus the local changes described in the
[quantization handoff](a5-fixpipe-quantization-handoff.md). Line numbers
refer to that working tree. The [current pass documentation](en/dev/passes/21-fold_fixpipe_store_cast.md)
describes the existing behavior. The revisions and experiments below are proposed.

[First experiment results](#first-experiment-results-2026-12-17) cover the DeepSeek and GLM controls.
[Follow-up experiments](#follow-up-experiments-2026-12-17) cover both split sizes,
FIFO reuse and exceptional FP32 values.

## Decision

Start with one question shared by three compiler stages. Can a single unscaled
conversion reproduce the rounding requested by this cast? Check that once in
shared C++ code. Each caller still proves where it is safe to move the conversion,
asks the backend whether that instruction is supported, and decides whether to
apply a complete rewrite. Record those decisions separately.

The first revision should produce identical code on all existing cases. Preserve
the independent Mat optimization, the separate opt-in `FoldFixpipeStoreCast`
pass, the current opt-in Vector experiments, and all disabled behavior. Keep the
existing PR separate. No new pass, serialized IR attribute, environment variable,
Python API or public flag is needed for this consolidation.

### Why keep three callers?

| Information needed | Earliest useful point on opt-in A5 | Local responsibility |
| --- | --- | --- |
| Which narrow result can feed the next matmul? | `AutoTileMatmulL0` | Choose scratch dtype before grid selection. Preserve all matmul users and capacity checks. |
| Did the author specify a byte cast directly? | `FoldFixpipeStoreCast` after slice canonicalization | Prove accumulator origin, views, partial validity, destination, order and exclusive use before cast legalization. |
| Which transfers share storage and synchronization? | `ExpandMixedKernel` after memory inference and lane splitting | Check the complete FIFO, including reverse traffic, per-lane layout, aliases, final readers and release points. |

A single early rewrite would have to predict the final FIFO. A late rewrite
would miss the Mat scratch decision and could erase authored rounding.
For example, FP32 `2.5001` rounds directly to integer 3. Converting it to
FP16 first produces 2.5, which rounds to even integer 2. After
`src/ir/transforms/legalize_tile_cast_pass.cpp:382–404`, an inserted FP16
step and an authored one can look alike. A late fold may implement the FP16
step during transfer only if it preserves the subsequent byte conversion.
Keep the ordering in `src/backend/ascend/ascend_lowering_passes.cpp:38–56`.

## Proposed revisions in dependency order

### 0. Pin decisions before moving logic

Save the working diff **including untracked sources** and hash it alongside
the compiler, PyPTO-Lib `77d40edb`, PTOAS, PTO-ISA, CANN and test inputs.
The current local baseline patch `build_output/fixpipe-survey/split-changes.patch`
has SHA-256 `c4c6c588337e2b86b03ce1e4f400714469966918b9bb9862ee387932d3c7dad8`.
Use the same checkout to rebuild each revision. Retain normalized pass dumps,
emitted PTO, helper sources, output hashes and the exact eligibility inventory.
Compare old and new with the option both off and on. Record a separate A2/A3
baseline for the existing Mat path.

Add these characterization tests before replacing the predicates.

| Existing test file and starting point | Cases and expected behavior |
| --- | --- |
| `tests/ut/ir/transforms/test_auto_tile_matmul_l0.py:3766–4010,4813–4963` | Cover both fitting and tiled outputs, K splitting, two matmul consumers, a non-matmul reader, explicit storage, partial rows, and the flag off. Preserve the existing Mat results. |
| `tests/ut/ir/transforms/test_fold_fixpipe_store_cast.py:93–294,363–421,935–990` | Use the same BF16 and FP16 cast matrix on GM and Vector. Check RINT, default ROUND, TRUNC, explicit saturation on/off, identity, shared values and mixed FIFO payloads. Preserve direct byte, INT32 via FP32 and explicit FP16 cases separately. |
| `tests/ut/codegen/test_direct_fixpipe_writeback.py:75–215` and `tests/ut/codegen/test_c2v_fixpipe.py` | Check emitted conversion, remaining casts, slot sizes, matching peers and last-use release. Verify compiler-generated IR round-trips and both memory planners. |

Test optional scratch, layout and compact attributes on paths that accept them
in the frontend. Keep rejection at the same stage for unsupported combinations.
Include a reduction carried through a loop, an intervening effect, mutable
aliases, an outlined read-only Vector helper and a writable helper argument.

### 1. Extract one numerical predicate

Introduce a private inline utility in
`src/ir/transforms/utils/fixpipe_cast.h` in `pypto::ir`. Use the existing
operator identity and cast helpers. This proposed signature takes the
**immediate** input and output types from the caller.

```cpp
inline bool MatchesUnscaledFixpipeNarrowing(const CallPtr& cast, DataType src,
                                             DataType dst) {
  return cast && IsOp(cast, "tile.cast") &&
         cast->GetKwarg<DataType>("target_type") == dst &&
         src != dst && CubeWritebackSupportsDataType(src, dst) &&
         IsImplicitSaturationRintCast(cast);
}
```

Use this on verified, typed IR. The current shared dtype predicate at
`src/ir/op/type_inference.cpp:616` also accepts identity. Exclude identity
explicitly. If the dtype table grows, require a test proving that the new
pair shares this rounding contract before admitting it. Reuse
`include/pypto/ir/cast_saturation.h:68–96` for IR intent. Emitted saturation
defaults answer a different question. Keep argument count, metadata, allocation
and use checks at the caller. The registered schema in
`src/ir/op/tile_ops/unary.cpp:390–407` allows optional scratch and layout
metadata. Mat currently has different structural guards from GM and Vector.

| Migration order and file | Before | Proposed change |
| --- | --- | --- |
| 1a. `src/ir/transforms/auto_tile_matmul_l0_pass.cpp:2109,2163,2462` | Mat spells out the dtype pairs locally. | Call the shared predicate at both grid selection and fitting-output remap. Keep source-type null checks, the L0 budget and the all-matmul-users proof. |
| 1b. `src/backend/ascend/fold_fixpipe_store_cast_pass.cpp:552–616,637–696` | `MatchesRounding` also validates a widening step on the byte path. | Retain the structural walk. At `PlanStore`, use the shared predicate for the terminal floating narrowing. Separate validation of the INT32 → FP32 intermediate and the saturating byte result. Preserve `ByteScale` and the final candidate support check. |
| 1c. `src/ir/transforms/expand_mixed_kernel/fixpipe_cast.cpp:142–150,178–207` | The visitor checks rounding and later code checks dtype. | Keep the candidate cast call with the use record, then call the same predicate with the receive and cast-result types. Independently verify that the receive is the unchanged accumulator payload. |

For example, these are the expected transformations in schematic IR. The
refactor must keep the existing emitted forms.

```text
Before                                      After
store(cast_rint(acc, bf16), y_bf16)         store(acc, y_bf16)
matmul(cast_rint(acc, fp16), b)             matmul(assemble_fp16(acc), b)
widen(cast_rint(receive(acc), bf16))        widen(receive_bf16(acc))
store(cast_trunc(acc, bf16), y_bf16)        unchanged
store(cast_i8(cast_fp16(acc)), y_i8)        keep the authored FP16 rounding
```

The third example keeps the widening because BF16 rounding is observable.
Use existing definition and use indexes, including loop-carried variables,
calls and task submissions. Never rescan a function for each candidate.
Aim for linear traversal and at most O(N log N) total work.

### 2. Consolidate decisions while keeping typed hardware checks

Keep three independent questions for each candidate.

1. **Numerical equivalence.** The shared predicate covers unscaled narrowing.
   Saturating byte conversion uses its own proof of source type, scale,
   intermediate precision and tie behavior. Keep that proof with GM until
   a second use needs it. A representable scale such as a rounded encoding
   of 0.3 can still change the answer.
2. **Instruction and dataflow legality.** Use the existing typed backend
   checks below. A target may allow an explicit instruction that an automatic
   rewrite cannot prove equivalent. Keep explicit controls intact.
3. **Selection.** A complete legal plan may be held back for performance.
   Preserve current behavior through the parity run. Evaluate any policy
   change in a separate revision.

| Existing authority | Responsibility after consolidation |
| --- | --- |
| `src/backend/ascend/ascend_fixpipe_spec.cpp:23–56` and `src/backend/ascend/pto_ops_memory.cpp:1245–1283` | GM stride and shape, supported scale encodings and operation checks. Preserve `target.CheckOpSupport` on the actual replacement. |
| `src/backend/ascend/pto_ops_datamove.cpp:2123–2138` | Mat instruction legality. Check parity with `SupportsUnscaledMatWriteback` for the selected instruction before changing any earlier dispatch. |
| `include/pypto/ir/acc_push_epilogue.h:35–70` and `src/ir/transforms/utils/cross_core_pipe.cpp:493–523` | Resolve the unique unscaled push encoding by control, source and result. Replace the two local dtype-to-string branches. Preserve the existing layout-only path. Test that each supported narrowing maps to exactly one mode. |
| `src/backend/ascend/ascend_cross_core_plan.cpp:59–88` | Check split geometry, full validity and lane pitch. Keep automatic pipe ownership and memory-planner limitations distinct from instruction restrictions. |

Avoid a new destination-by-dtype table. In particular, the GM pre-quantization
table does not describe the Vector push instruction. Do not add kernel names
or empirical shape thresholds to legality.

### 3. Separate eligibility from application on the shared FIFO

Today `FoldFixpipeBoundaryCasts` validates and then mutates the transfer map.
Split it at `src/ir/transforms/expand_mixed_kernel/fixpipe_cast.cpp:214`.
Declare the internal plan and functions beside the current declaration in
`src/ir/transforms/expand_mixed_kernel/fixpipe_cast.h:28`. A plan owns the
target dtype, split mode, receive substitutions and any reverse-pipe IDs
for one function. It lives only until that function is rewritten.

The proposed call sequence in `src/ir/transforms/expand_mixed_kernel_pass.cpp:2706–2725`
keeps the existing target, option and planner guards. The following is pseudocode.

```cpp
auto plan = PlanFixpipeBoundaryCasts(program, split_region, stmts, boundary_moves);
if (plan && ShouldApply(*plan)) {
  ApplyFixpipeBoundaryCasts(*plan, boundary_moves, superseded);
  c2v_dtype = plan->dtype;
}
```

If a single receive still needs FP32, a reader escapes, or one payload
disagrees, leave every transfer and pipe ID intact. Keep the release after
the last actual read, including synchronous outlined functions. Keep
cross-core handshakes in the transport lowering. Leave ordinary intra-core
synchronization to PTOAS.

During the parity revision, apply every currently accepted plan. Evaluate
an unsplit-only release candidate separately by changing only selection in a
second pinned build. Keep the paired path available in the investigation
branch. Do not silently change what the existing opt-in flag does during
the refactor. No upstream policy change until the results below are reviewed.

### 4. Measure coverage by capability

Extend `tests/benchmarks/a5_fixpipe_boundary_scan.py:117–161` and reuse the
SSA index in `tests/benchmarks/a5_fixpipe_row_scan.py:41–114`. Snapshot the
same sources at the stage that still exposes each operation. Report
narrowing, saturating integer conversion, scaling and ReLU as primary
categories. Record the destination, split mode and memory planner as columns.

The current scanner infers a kernel outcome by counting printed casts and
pipe attributes. Correlate each candidate with the actual producer and
consumer in before/after IR. Use the compiler's plan or a test-only observer
for the reason. Do not duplicate the legality algorithm in Python. When
there is no proof of attribution, label the candidate unresolved.

```text
entry | source site | instance | capability | ordered steps | destination
      | planner | split | arithmetic proof | transport | policy | emitted | reason
```

Track distinct sites, specializations, skipped entry points and physical
kernels separately. For example, the DeepSeek O projection contributes one
site, 64 replayed instances and two measured shapes. It can remain eligible
when policy withholds paired writes. Keep the two GM surveys separate.

## Experiments and decision criteria

### E0. Check refactor parity after each revision

From the dedicated checkout, use the [testing workflow](../.claude/skills/testing/SKILL.md).
The focused host checks start with the following commands.

```bash
source .claude/skills/testing/load-env.sh
export PYTHONPATH="$PWD/python:$PWD:${PYTHONPATH:-}"
cmake --build build --parallel "$PYPTO_BUILD_JOBS"
python -m pytest -n "$PYPTO_TEST_JOBS" -q --require-ptoas \
  tests/ut/ir/transforms/test_{fold_fixpipe_store_cast,auto_tile_matmul_l0,legalize_tile_cast}.py \
  tests/ut/ir/transforms/test_{expand_mixed_kernel_a5,expand_mixed_kernel_a2a3,expand_mixed_kernel_split_aiv}.py \
  tests/ut/codegen/test_{direct_fixpipe_writeback,c2v_fixpipe,pto_codegen_cross_core}.py \
  tests/ut/ir/verifier/test_fixpipe_epilogue.py
```

Also repeat the previous 1,217-test selection, round-trip, cache separation,
lint and type checks. Run the [boundary replay](a5-fixpipe-quantization-handoff.md#repeating-the-boundary-survey)
on identical captures. Stop the migration for any unexplained change in
eligibility, IR, generated instructions or enabled/disabled behavior.

| Baseline | Acceptance criterion |
| --- | --- |
| [Fresh GM survey](assets/a5-fixpipe-quantization/fresh-summary.csv) | Across 363 reached model entries, reproduce 19 BF16 occurrences at six sites, zero FP16 and zero byte folds. Include the earlier vision and isolated fixtures independently where available. |
| [Vector survey](assets/a5-fixpipe-quantization/boundary-sites.csv) | Reconcile 517 transfers at 78 sites from 339 entries. Reproduce 17 unsplit and 64 split BF16 folds, 145 INT32 → FP32 kept, 291 without a direct cast. |
| Mat | Replay both A5 and A2/A3 tests, plus Qwen `solve_tril.py` as an existing FP16 control. Preserve scratch dtypes, assembly and final stores with either flag setting. |

### E1. Reconfirm the established gains on physical A5

Use `tests/benchmarks/a5_fixpipe_device.py:32–225` for all six
[KDA W/U cases](a5-fixpipe-quantization-handoff.md#repeating-the-kda-benchmark),
then the DeepSeek LM head and five GLM projections. Add representative GM
controls from Qwen, GLM indexer, attention and DeepSeek vision. Check the
original, refactored and disabled builds using the same input fixtures.
The refactor should retain the [measured KDA savings](assets/a5-fixpipe-quantization/boundary-a5.csv)
of 9.48–14.82% within run-to-run variation. Compare paired results against
a repeated unchanged build. Count an isolated kernel separately from its
wrapper, especially where full entry verification still fails.

### E2. Diagnose the DeepSeek regression before changing split selection

The [measured O projection](assets/a5-fixpipe-quantization/split-a5.csv)
took 40.047 → 43.7115 µs at 128 rows and 40.6005 → 43.4545 µs at 113 live
rows. There is one FIFO transfer per block. The producer has no second push
that could wait for the first slot. The consumer's return of the slot can
still affect the final producer wait at kernel exit. This is a hypothesis.

First make the previous projection adapter reproducible beside
`tests/benchmarks/a5_fixpipe_split.py:47–123`. Reuse
`tests/benchmarks/a5_fixpipe_device.py:125,213` for build and reporting.
Use the [recorded caller and helper procedure](a5-fixpipe-quantization-handoff.md#repeating-the-split-probes).
Keep diagnostic instruction edits inside the benchmark. Compare the same
32 Cube blocks, 64 Vector lanes, weights, mapping and FP8 helper work.

**First control.** In the paired BF16 path reserve the same 65,536 bytes
per lane with identical buffer addresses in both variants. Change the native
FIFO depth from one to two, keeping a single transfer and using only slot
zero. Check that both variants fit UB and that the helper and useful data
moves match in machine code. With the pinned PTO-ISA, one push at depth
one has one pending credit and at depth two has zero. Verify both lanes
against `include/pto/common/fifo.hpp:209–242`,
`include/pto/npu/a5/TFree.hpp:40–51` and `include/pto/npu/a5/TPush.hpp:864–877`.
This tests the free notification and final wait together. Never remove a
required wait or free a borrowed slot early. Keep the FP32 baseline at depth one.

**Follow-up controls.** Run A through D on both row counts, with depth one.
Inspect the emitted machine instructions, addresses and synchronization before
interpreting a difference.

| Arm | Producer | Consumer sequence | Comparison |
| --- | --- | --- | --- |
| A | Original split FP32 push | Cast to private BF16, release FP32 slot, run Vector helper | Reference |
| B | Same as A | Cast to private BF16, run the same helper, release FP32 slot | B − A tests release timing with unchanged arithmetic |
| C | Two single-lane FP32 writes | Same as B, same padded FP32 slot and same helper | C − B tests the paired write path without changing dtype |
| D | Two single-lane BF16 writes | Read borrowed BF16 in helper, then release | D − C combines conversion, traffic, buffer placement and helper interface |

If C cannot reproduce the FP32 layout, record it as unavailable. If D − C
dominates, test matched buffer placement and a private BF16 copy control.
Account for the copy's own cost. Deriving the second helper pointer from the
first already lost all 32 paired comparisons. A pointer-only explanation has
weak support. Use device stall counters if supported and separate profiled
diagnostic runs from timing. Repeat multi-transfer row and column cases
at depths 1, 2 and 3 to cover actual slot reuse separately.

**Decision.** Require bit equality for the 1,048,576 FP8 and 32,768 scale
bytes per projection, agreement on 113 live rows and zero padding. Repeat
both axes and dtypes against the independent host reference. Keep paired
writes experimental if the full or tail projection still regresses or the
evidence is inconclusive. If a control reveals a remedy, implement it
generally and rerun compiler-generated A/B tests before rollout. A synthetic
128 × 256 transfer alone cannot justify the change.

### E3. Test the next operation, ReLU

Run independently of E2 once the baseline is pinned. Scan maximum with zero
across all three destinations and check its exact order relative to casts,
scaling and other readers. The confirmed site at PyPTO-Lib
`glm5_3_flash/indexer.py:395–400` provides a realistic test.

```text
Before   dots = matmul(keys, query) → maximum(dots, +0) → weights → row sum
Trial    dots = matmul(keys, query) → FIXPIPE ReLU     → weights → row sum
```

Use the existing unsplit `normal_relu` / `no_convert` epilogue as a
benchmark control. Keep the weighted reduction and valid-tail masking.
Check signed zeros, both NaN operand orders, infinities, subnormals, negative
weights, ties and a second reader of the unrectified value. The earlier
probe matched 1,024 words but won only 16 of 32 event pairs. Require
semantic equivalence and a reproducible gain in the real kernel before adding
an automatic matcher. If justified, represent the ordered activation in the
shared proof and reuse the transport checks. Do not commute it across a scale.

### E4. Revisit scaling only with a new proof or a real candidate

Keep the direct byte path and test it with
`tests/benchmarks/a5_fixpipe_byte_store.py:41–137`. Include signed powers
of two, factor 0.3, INT32 precision boundaries, byte ties, overflow and
explicit FP16 intermediates. Compare direct byte semantics to a one-round
saturating reference and explicitly staged semantics to the staged reference.
Compare refactored versus prior compiler outputs separately.

Retain Vector execution for row-derived scales and unsupported INT32 → FP32
conversions. A new scale candidate must be available at the transfer,
representable on the correct axis and equivalent under the declared arithmetic.
Use the [physical row evidence](assets/a5-fixpipe-quantization/exact-a5.json)
as a negative control. On the shared-scale stress set FIXPIPE missed 2,806
exact results versus 1,020 on Vector. Treat `tile.quant` as a separate
Vector simplification. Do not spend device time repeating unchanged failures.

### Device protocol and release criteria

- All NPU work goes through TaskQueue with one automatically assigned device.
  Prepare fixtures, compile, link and inspect code on the host before dispatch.
  Only launch the built job and collect device events under the lease. Export
  traces, check outputs and compute statistics after release. Use the
  [existing queue commands](a5-fixpipe-quantization-handoff.md#repeating-the-split-probes).
- Use identical inputs within each pair, two seeds and independent repeat
  runs. Keep 12 warmups per arm, 32 alternating pairs of 100 launches and
  512 profiled launches per arm. Compare kernel medians and paired event
  differences. Report TaskQueue IDs, toolchain, hashes, spread and the
  95% interval obtained by resampling paired blocks. Treat launches inside
  one block as correlated.
- Estimate noise with an unchanged A/A control. Require consistent direction
  across repeats and a paired interval beyond the control band to claim a
  win. Report inconclusive measurements separately. Require numerical parity
  before considering timings and report memory savings independently.
- Review the numerical refactor first, then the FIFO plan separation. Advance
  unsplit folding independently if parity and KDA hold. Make any change to
  split selection or activation support a separate review with physical
  evidence. Update both language versions of the pass documentation when
  behavior changes.

## First experiment results, 2026-12-17

The working compiler still uses the original opt-in policy. These are
measurements of isolated kernels with seeded inputs, not model latency.
The 339-entry boundary replay reproduced the saved 517 transfers byte for
byte, including all 81 BF16 folds. The proposed consolidation remains pending.

### E2. The final credit handshake accounts for most of the slowdown

The [DeepSeek projection measurements](assets/a5-fixpipe-quantization/projection-controls-a5.csv)
cover 32 TaskQueue jobs. Each comparison ran with seeds 8 and 9 at 128 and
113 live rows. Each arm matched the reference run of A for all 1,048,576
FP8 bytes and 32,768 scale bytes per case, including zero padding. This is
an equivalence check against the Vector kernel.

A through D follow the [controls above](#e2-diagnose-the-deepseek-regression-before-changing-split-selection).
P runs D with the buffer addresses and 65,536-byte reservation of Q, while
keeping depth one. Q uses the compiler's own depth-two configuration.
The device disassembly from setting `slot_num=2` before `ExpandMixedKernel`
matched the measured depth-two control exactly. Both P and Q emit two
FIXPIPE writes and publish readiness to both lanes. Q eliminates the final
two producer waits and the associated Vector notifications for this one push.

| Comparison | What changes | Paired latency change over four runs (µs) | Second arm faster |
| --- | --- | ---: | ---: |
| AA | Original against itself | −0.09 to +0.11 | 64/128 |
| AB | Return FP32 slot after the Vector helper | +3.02 to +3.57 | 0/128 |
| BC | Issue two FP32 writes | +0.61 to +0.71 | 0/128 |
| CD | Convert during writes and borrow BF16 through the helper | −1.02 to −0.94 | 128/128 |
| AD | Original against the one-slot fold | +2.31 to +3.49 | 0/128 |
| DP | Reserve space for a second slot, keep depth one | −0.14 to +0.11 | 68/128 |
| PQ | Select depth two at fixed addresses | −3.25 to −2.85 | 128/128 |
| AQ | Original against the two-slot fold | −0.33 to −0.19 | 99/128 |

The direct AQ profiler comparisons show the recovery. The small residual
advantage needs more evidence. One tail event interval reaches −0.150 µs,
inside the conservative ±0.154 µs envelope of the AA intervals. The trials
used different physical cards across jobs, with each pair on the same card.
Do not add deltas across separate jobs.

| Live rows | Seed | Original (µs) | Two-slot fold (µs) | Latency saved |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 8 | 43.0030 | 42.7695 | 0.54% |
| 128 | 9 | 42.0630 | 41.7505 | 0.74% |
| 113 | 8 | 41.3500 | 40.9990 | 0.85% |
| 113 | 9 | 41.5940 | 41.2530 | 0.82% |

Q reserves 65,536 bytes per lane versus 131,072 for A and 32,768 for D.
The benchmark changes an explicit one-slot setting. Keep that choice with
the caller. Next, evaluate a general protocol for a provably single transfer,
using the existing credit rules. Verify that explicit depths remain honored,
the UB allocation fits, and repeated transfers still wait before reuse.
No global increase to FIFO depth is justified by this case.

### E3. GLM indexer ReLU has a small measurable effect

The [GLM measurements](assets/a5-fixpipe-quantization/indexer-relu-a5.csv)
cover eight jobs including four unchanged controls. The actual
`glm5_3_flash.layer.prefill_sparse_attention` capture supplies the
`indexer_select_scores` function. The trial changes only the lowered PTO.
It selects `normal_relu` with `no_convert`, removes the maximum with zero and
keeps the received slot live through the column multiply. The gather, signed
weights, row reduction and masking remain in both arms.

| Blocks | Seed | Vector maximum (µs) | FIXPIPE ReLU (µs) | Latency saved |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 50.7350 | 50.4975 | 0.47% |
| 1 | 9 | 51.0010 | 50.7590 | 0.47% |
| 8 | 8 | 91.1040 | 90.8800 | 0.25% |
| 8 | 9 | 90.9805 | 90.7425 | 0.26% |

The four trials matched bitwise on 36,864 FP32 scores including 9,244
padding positions. Both versions also matched an independent NumPy
reference with small integer BF16 inputs and weights in eighths. The
eight-block case uses 513 to 2,048 live scores per token. The trial won
126/128 paired blocks. Its smallest 95% interval endpoint in magnitude
was 0.186 µs, beyond the unchanged control envelope of 0.030 µs.
This supports further testing on other cards. Before automatic rewriting,
prove equivalence for the relevant exceptional values and keep original
values available for any additional readers.

### Reading the measurement files

All 40 jobs used the [device protocol](#device-protocol-and-release-criteria).
Each CSV row identifies the TaskQueue job, physical card, paired library hash
and fixture hash. Off and On mean the first and second arms in the pair.
Kernel columns report medians from 512 profiler launches per arm. The event
difference is the median of 32 second-minus-first differences from alternating
100-launch blocks. Negative values favor the second arm. Bounds use 10,000
bootstrap resamples stratified by launch order. Each seed used a separate
job. The measurements do not establish variation across repeated runs of a
single seed on every card.

## Follow-up experiments, 2026-12-17

The follow-up used 91 physical TaskQueue jobs on A5 cards 4 and 6. All
binaries and inputs were prepared before scheduling. Profiling export and
validation ran after device release. The 88 timed jobs used the same protocol
as above. Three instrumented jobs were used only for correctness. The VPTO target
attribute query fell back to configured defaults during projection builds.
The compiler policy is unchanged. The one-way handoff and activation are
benchmark edits to generated code.

### E2. A single transfer can use a dedicated buffer

The [expanded IR survey](assets/a5-fixpipe-quantization/single-transfer-survey.csv)
covers all 81 BF16 folds. All 64 split occurrences come from one DeepSeek
source site. Both peers have a single unconditional transfer with one release,
depth one and no reverse transfer. Of these, 30 reserve 32 KiB per lane
and 34 reserve 20 KiB. The other 17 folds have either depth two or reverse
traffic. Counts describe captured functions. Only one representative of each
split size was timed.

R uses the same reserved address and capacity as D. Instead of constructing
a ring, R writes both lanes into that dedicated storage, calls the existing
producer `record` once for the split and has each consumer `wait` before
reading. The buffer stays live through the helper until block exit. Neither
side creates or consumes a return credit. Linked assembly confirms two
converting writes, two readiness signals and the matching Vector waits.
The change requires a proof that neither storage nor flags can be reused
while a lane is still reading. Dropping just the producer waits on a live
FIFO would leave unmatched notifications.

The [40 projection trials](assets/a5-fixpipe-quantization/projection-handoff-a5.csv)
cover seeds 8 and 9, full tiles and tails of 113 and 65 live rows. Every
active FP8 byte and E8M0 scale byte matched the original 128-row Vector
reference for the same seed. Inactive rows within the tile were zero.
The 80-row tests also preserved all 405,504 guard bytes per arm after
the tile. A, D and Q retain their definitions from the first experiments.

| Tile rows | Per-lane reservation | R vs one-slot D, paired time saved | R vs original A, profiler latency saved | R faster than A by profiler |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 32 KiB | 3.086–3.348 µs | −0.75 to 1.45% | 7/8 |
| 80 | 20 KiB | 1.787–2.481 µs | −0.61 to 1.62% | 6/8 |

R beat D in 256/256 paired event blocks. R and two-slot Q traded wins
64/128 on the 128-row case. The evidence supports recovering the
synchronization cost without increasing the caller's reservation.

The smaller advantage over Vector depends on launch order. The AR and RA
pairs swap which kernel is linked as Off. Each job alternates Off-first and
On-first. The CSV records the median On-minus-Off event difference for
each order. As a sensitivity check, `balanced_us` averages each two
adjacent opposite-order differences and takes the median of those 16
averages. After orienting both AR and RA as time saved by R, this gives
0.255–0.392 µs at 128 rows and 0.118–0.238 µs at 80 rows. Unchanged
AA and RR controls reached 0.077 µs in magnitude. This is an exploratory
comparison. Some profiler runs regressed, and the device assignment also
changed across jobs.

**Recommendation.** Keep the existing cast eligibility rules. Evaluate
a dedicated handoff only when the compiler proves one matched transfer,
exclusive ownership until exit and no conflicting flags. Preserve the FIFO
when reuse, control flow or another reader prevents that proof. Recheck
the runtime wrapper before rollout, especially when it can reuse UB or
flags across consecutive invocations.

### E2. Repeated transfers still require FIFO synchronization

The [24 reuse trials](assets/a5-fixpipe-quantization/split-reuse-a5.csv)
ran the compiler's ordinary ring protocol on nine distinct 64 × 64 results
per run, two input seeds, FP16 and BF16, and both split directions.
All 884,736 output words per arm matched the independently rounded host
reference exactly. These trials compare the Vector cast and the two-write
fold. The single-use protocol was never applied to a repeated transfer.

| Slots | Row split, latency saved | Column split, latency saved |
| ---: | ---: | ---: |
| 1 | −6.14 to −3.13% | 6.03 to 6.11% |
| 2 | −3.70 to −3.25% | 6.07 to 6.38% |
| 3 | −0.69 to −0.30% | 7.89 to 9.39% |

Column splits won 384/384 event pairs. Row splits won 0/256 at depths one
and two and 62/128 at depth three. These small tests on card 4 justify
investigating the cost of each direction. They do not establish a tile
size or split direction as a legality restriction.

### E3. ReLU reproduced on two cards

The [24 timing jobs](assets/a5-fixpipe-quantization/indexer-repeat-a5.csv)
include 12 unchanged controls. The 12 comparisons matched all 110,592
scores bitwise and also agreed with the independent reference. Seeds 8
and 9 were repeated, with 10 and 11 added in the first round.
The activation won 384/384 paired blocks compared with 193/384 for the
unchanged control. Auto-assignment placed nine activation trials on card
6 and three on card 4.

| GLM indexer | Paired latency saved (µs) | Profiler latency saved |
| --- | ---: | ---: |
| 1 block | 0.245–0.260 | 0.46–0.48% |
| 8 blocks | 0.206–0.272 | 0.23–0.29% |

The [three correctness probes](assets/a5-fixpipe-quantization/indexer-edges-a5.csv)
captured the unmodified dots and the activation before weighting and
reduction. The two BF16 matrix products produced infinities and NaNs but
no negative zeros or subnormals. For the third probe a zero INT8 product
with INT32 bias placed 1,024 distinct words in the accumulator, repeated
over 64 rows. The unrectified FP32 transfer reproduced every injected bit.
This diagnostic isolates the transfer from matrix arithmetic.

Across 196,608 activations, FIXPIPE, Vector scalar maximum and both operand
orders of Vector tile maximum with positive zero agreed bitwise. Both
paths mapped negative zero to positive zero, retained positive subnormals
and produced `0x7fffffff` for all tested NaNs. The final 6,144 scores also
matched. In the injected case 40,512 raw words differed from the activated
result. A second reader of the original value must keep access to it.

**Recommendation.** Prototype an opt-in rewrite for an exclusive FP32
accumulator transfer followed by maximum with positive zero. Keep the order
relative to scaling, casting, weighting and other uses. Prove that the
selected transfer accepts this activation and that all readers can use the
result. Otherwise preserve the original transfer. Repeat the GLM measurements
on compiler output before enabling the rewrite.
