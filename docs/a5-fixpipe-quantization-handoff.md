# A5 FIXPIPE quantization recovery handoff

Checkpoint on 2026-12-16. Continue on `tonibohnlein/pypto` branch
`a5-fixpipe-quantization`, based on `a5-fixpipe-store-cast-main` at
`6cc040db8b86832eb4b07fbae139d205c7a22827`. The parent PR is
[hw-native-sys/pypto#3928](https://github.com/hw-native-sys/pypto/pull/3928).
Keep the quantization work separate. Leave the AutoLayout workspace untouched.
The existing checkout is `build_output/a5-fixpipe/build_output/a5-fixpipe-main`
relative to the original PyPTO workspace. If unavailable, clone this branch into
a dedicated directory and initialize submodules. Build in that checkout.

Physical A5 execution resumed after the restart.
All physical execution must use TaskQueue, one automatically assigned device
per job. Keep compilation, fixture preparation, scoring and profiling analysis
outside the reservation. Use the assigned `TASK_DEVICE` and leave
`ASCEND_RT_VISIBLE_DEVICES` unchanged.

## Follow-up after restart

The local opt-in path now also narrows FP32 Acc → Vector transfers to BF16
or FP16 in `ExpandMixedKernel`. The GM fold runs earlier and remains separate.
The two stages share the option. See the [legality conditions](en/dev/passes/21-fold_fixpipe_store_cast.md).
The unsplit path handles reverse traffic with independent pipes and follows
registered, non-mutating views through their last reader. No model names or
tile-size thresholds enter the decision. The option remains off by default.
The focused regression run passed 1,217 tests. The final compiler reproduced
both measured projection callers and vector helper sources, plus the PTO
and generated C++ for all ten synthetic split variants, byte for byte.

### Boundary survey

The [boundary inventory](assets/a5-fixpipe-quantization/boundary-sites.csv)
covers PyPTO-Lib `77d40edb` after `LowerAutoVectorSplit`. It counts direct
SSA users of Acc → Vec moves and shards. Reused functions and repeated
specializations count once per occurrence. Source sites refer to transfers.
These numbers overlap earlier surveys and use a different set of entries.

Of 435 top-level JIT and factory entries, 339 reached this snapshot.
Two failed to import, 88 failed specialization and six failed tensor-to-tile
conversion. Individual pass replay skips the full pipeline's input checks.
It found 517 transfers at 78 source sites. Replaying mixed expansion off/on
in isolation gave the following inventory.

| First user | Instances | Sites | Outcome |
| --- | ---: | ---: | --- |
| FP32 → BF16, automatic unsplit | 17 | 7 | All folded across 13 entries |
| FP32 → BF16, split between lanes | 64 | 1 | All folded with PyPTO memory planning |
| INT32 → FP32 | 145 | 21 | Kept on Vector |
| Other or unobserved direct user | 291 | 49 | No direct cast counted |

Ten of the unsplit folds were already handled by the one-way prototype. The six
`deepseek_v4_1_flash/lm_head.py` instances and one `glm5_3_flash/kda.py`
instance need reverse transfers. KDA also reshapes the cast output.
No direct FP16 or byte cast appeared at the surveyed boundary.

A5 capabilities depend on the destination, layout and lane count.

- Acc → GM supports narrow stores and selected scaled or saturating stores.
  Acc → Mat can narrow through the L0 writeback path. Acc → Vec can narrow
  during an unsplit push. See `ascend_fixpipe_spec.cpp` and `acc_push_epilogue.h`.
  Explicit controls also expose scaled byte, BF16, FP16 and selected
  low-precision floating-point conversions. A scale's direction, encoding,
  rounding and availability at push time are part of the operation.
- DeepSeek V4.1 `o_proj.py` line 750 shards the accumulator before BF16 rounding.
  An isolated dual-destination BF16 move failed to compile in the pinned
  A5 PTO-ISA. `TMov.hpp` checks that both split modes use NoQuant and NoRelu.
  Ordinary TPUSH also derives the receive type from the producer.
  The compiler now issues two single-destination writes for this pattern.
- The A5 Acc → Vec conversion table has no plain INT32 → FP32 mode.
  GLM `linear.py` line 188 then multiplies by independent row and column scales.
  One scalar or column scale cannot perform both.
- DeepSeek MTP `prefill_indexer.py` line 603 multiplies before casting to FP16.
  The scale 1/√8192 rounds to 0.011048543 in FP32. Clearing the low 13
  coefficient bits gives 0.011047363. Under this reduced-precision model,
  634 of the integer inputs 1 through 4096 produce different FP16 values.
  The first is 13. The physical probe confirmed each prediction.
- GLM `indexer.py` line 396 uses maximum with zero before weighting scores.
  A separate hand-edited PTO probe replacing that maximum with normal ReLU
  matched all 1,024 output bit patterns, including special values. Both
  versions took 2,973 modeled ticks. No automatic ReLU rewrite was added.

### Physical A5 results after restart

The [device measurements](assets/a5-fixpipe-quantization/boundary-a5.csv)
include TaskQueue IDs, physical device IDs, output counts, percentiles and
paired device events. The first twelve rows compare compiler output with
`enable_fixpipe_store_cast` off and on. The last four are hand-lowered
experiments. The stack used CANN 9.3.0 beta 1 and PTOAS 0.80.

The GLM-5.3 Flash rows isolate the actual `prefill_kda_wu` in-core function
from `glm5_3_flash/kda.py` after `LowerAutoVectorSplit`. Both variants use
the same remaining passes, worker mapping and seeded synthetic inputs.
The full wrapper fails parameter-order verification in both configurations.
These numbers apply to the W/U kernel only. The fold moves FP32 → BF16
before a reshape onto the Cube-to-Vector push. It removes one of six Vector
conversions and reduces a ring slot from 8,192 to 4,096 bytes.

| Requests × tokens | Heads per request | Blocks | Off (µs) | On (µs) | Speedup | Latency saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 16 | 1 | 1 | 3.2875 | 2.976 | 1.105× | 9.48% |
| 1 × 32 | 1 | 1 | 5.2895 | 4.660 | 1.135× | 11.90% |
| 1 × 29 (tail) | 4 | 4 | 6.4295 | 5.770 | 1.114× | 10.26% |
| 1 × 32 | 4 | 4 | 6.459 | 5.817 | 1.110× | 9.94% |
| 1 × 256 | 4 | 4 | 33.861 | 28.844 | 1.174× | 14.82% |
| 8 × 128 | 4 | 32 | 37.4685 | 32.6925 | 1.146× | 12.75% |

Each latency is the median profiler `task_time(us)` over 512 launches per
variant. Profiling followed 12 warmups per variant and 32 alternating A/B
and B/A event pairs of 100 launches per arm. Events include launch pacing.
All 192 KDA event pairs favored folding. A fresh build repeated the four-head,
32-token case at 6.3995 → 5.769 µs on device 0
(`task_20261216_172153_2745738353`) and 6.512 → 5.8525 µs on device 1
(`task_20261216_172827_30112515927`).

All 1,388,544 W and U output elements agreed bit for bit, including computed
tail rows. Padding outside the output region retained its sentinels.
Against an independent NumPy matrix reference both variants had the same
12 BF16 differences in 694,272 W values and maximum absolute U error of
3.82 × 10⁻⁶ or less. All six other isolated projections were also bitwise
identical. DeepSeek V4.1 LM head (one vocabulary block) improved from
29.1595 to 28.610 µs. The other five GLM reductions of 0.48–0.95% are
small relative to the spread of individual measurements.

### Other A5 opportunities

- **Split BF16.** The dual-destination instruction disallows conversion.
  The initial hand-lowered 128 × 256 probe improved from 3.165 to 3.0275 µs.
  The [compiler-generated measurements](#split-transfers-on-physical-a5)
  show why that result alone cannot predict the projection's performance.
- **Scaled FP16.** At 1/√8192, the Vector result matched FP32 multiplication
  followed by FP16 rounding. FIXPIPE matched the reduced coefficient model.
  It changed 634 of 4,096 outputs despite taking 1.3085 versus 1.6385 µs.
  Keep the existing fallback unless scale and arithmetic equivalence are proven.
- **ReLU.** A hand-lowered replacement of maximum with zero by FIXPIPE ReLU
  matched all 1,024 output words including signed zeros and nonfinite inputs.
  Profiled time fell from 1.263 to 1.155 µs, but only 16 of 32 event pairs
  improved. Check the actual GLM indexer with its weighting and other users
  before adding a rewrite.
- **Row quantization.** The [physical check](assets/a5-fixpipe-quantization/exact-a5.json)
  ran on device 0 with PTO-ISA `b226bae3` in `task_20261216_172524_2883715539`
  and `task_20261216_172541_28948330012`. The explicit chain and `tile.quant`
  matched all 32,768 FP32 reference results. On the 20,480 inputs sharing
  a scale per tile, they missed exact 127x/m rounding on 1,020 values.
  Scalar FIXPIPE missed 2,806 and differed from the chain on 1,906.
  Its outputs matched the reduced-scale model exactly. Only the Vector paths
  ran on the remaining 12,288 mixed-scale inputs. Keep row scaling on Vector.

### Split transfers on physical A5

The [paired measurements](assets/a5-fixpipe-quantization/split-a5.csv)
include TaskQueue IDs, medians and percentiles from 512 profiled launches
per arm. Each job also alternated the order of 32 event pairs of 100
launches per arm. The last column counts pairs where enabling the option
reduced latency. All compilation, trace export and scoring ran on the host
outside the device lease.

| Workload | Transfers / slots | Off (µs) | On (µs) | Latency change | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 columns 32 × 64 | 9 / 2 | 3.116 | 3.135 | +0.61% | 15/32 |
| FP16 columns 48 × 96 | 7 / 3 | 3.7695 | 3.756 | −0.36% | 19/32 |
| FP16 rows 64 × 48 | 9 / 2 | 2.9535 | 3.070 | +3.94% | 1/32 |
| BF16 rows 96 × 80 | 7 / 1 | 4.531 | 4.708 | +3.91% | 0/32 |
| BF16 columns 128 × 256 | 1 / 1 | 3.156 | 3.0295 | −4.01% | 32/32 |
| DeepSeek V4.1 O projection, 128 live rows | 1 / 1 per block | 40.047 | 43.7115 | +9.15% | 0/32 |
| Same projection, 113 live rows | 1 / 1 per block | 40.6005 | 43.4545 | +7.03% | 0/32 |

Both arms matched all 164,864 independently rounded FP32 output words
across the five K = 32 probes. They exercise both axes, both narrow types
and ring wraparound. The DeepSeek cases compare the two compiled outputs.
All 1,048,576 FP8 bytes and 32,768 scale bytes matched per case. The first
113 rows matched the full run and the remaining 15 rows were zero. The
projection uses a physically full accumulator with masking in the consumer.
The compiler retains the Vector cast for a partially valid accumulator.

The 64 newly folded instances are specializations of one source site.
The hardware benchmark isolates the mixed O-A projection and its vector
helper from `deepseek_v4_1_flash.decode_c1a_reuse.l2_decode_c1a_reuse`.
It does not measure an entire decode or provide a model-level reference.
The fixture uses eight groups of 128 × 4096 by 4096 × 1024, FP8 E4M3
samples from ±0.5, ±1 and ±2 with unit E8M0 scales, 32 Cube blocks and
64 Vector lanes. Each block produces a 128 × 256 accumulator. The compiler
moves BF16 rounding to the two writes and preserves the FP8 quantizer.

For this projection, per-lane ring storage fell from 131,072 to 32,768
bytes and the private 32,768-byte cast tile disappeared. The second write
and the longer interval before slot release are possible costs. In a
diagnostic run, deriving the second vector buffer address from the first
in the single-slot case still lost all 32 event pairs (row `shared`).
This hand-edited control does not establish the cause of the slowdown.
Keep the path opt-in. Profile producer and consumer stalls separately
before deciding when to enable split conversion automatically.

### Repeating the split probes

Use the environment and PyPTO-Lib checkout described below. Start with
the same `lib` and `out` variables as the boundary survey.

```bash
bench=tests/benchmarks/a5_fixpipe_split.py
results="$out/split"
python "$bench" "$results" --prepare "$lib" || exit 1
for c in columns rows wide half tall; do
    (cd "$results/$c" && task-submit --device auto --device-num 1 \
        --max-time 140 --timeout 0 --ptoas none \
        --run 'FIXPIPE_TRACE="$PWD/prof" ./build/bench 32 100') || exit 1
    for d in "$results/$c"/prof/PROF_*; do
        msprof --export=on --output="$d" || exit 1
    done
done
python "$bench" "$results"
```

The projection used a separate replay of `l2_decode_c1a_reuse_incore_15`
and `l2_decode_c1a_reuse_vf_117` from the capture after `LowerAutoVectorSplit`.
Resume at `ExpandMixedKernel` with PyPTO memory planning. Use
`PTOCodegen.generate_bundle` to keep vector code out of the caller's
EmitC pipeline. The combined source failed on an FP8 load. Assemble the
caller at level 3 with sync insertion. Emit VPTO LLVM for the helper,
prepare it with `prepare_llvm_for_bisheng`, bind the `.vector` entry and link
device bitcode via `-cce-link-aicore-ll-module`. CANN 9.3 beta 1 disabled
textual IR in the target query, so PTOAS used its default device attributes.
Bind block and lane indices with `get_block_idx()` and `get_subblockid()`.
The synthetic driver above does not include this model-specific adapter.

### Modeled performance

The [paired measurements](assets/a5-fixpipe-quantization/boundary-camodel.csv)
are isolated single-block instruction simulations. Each number is one run
with deterministic inputs, measured as the latest final tick minus the
earliest start across the three core-0 instruction logs. The CANN 9.3 beta
simulator was loaded from the Ascend950PR_9571 path. Its driver stub
identified the model as Ascend950PR_9589. Timing differences below 1%
should be treated as inconclusive. The simulation used no physical NPU.

The GLM projections used 16 rows and worker zero. The isolated DeepSeek
projection used 32 valid rows, one 256-column vocabulary block, K=5120
and 40 padded input transfers. The full-width isolated kernel assembled
separately. Four DeepSeek elements differ from a float64 dot product rounded
through FP32 to BF16, identically with the option off and on. This comparison
includes accumulation order. The two compiled outputs matched bit for bit.

The distributed DeepSeek and GLM KDA wrappers fail input verification with
the option off and on. Their individual kernels assembled through PTOAS
0.80 from boundary snapshots. KDA used one request, head zero, 16 or 32
tokens, and 32 or 48 scratch rows respectively. The harness used those
bounds to allocate buffers for computed strides. Kernel C++ was unchanged.
Both outputs matched bit for bit. All BF16 W values also matched a host
matrix reference. Maximum absolute U differences from that reference were
9.54×10⁻⁷ and 1.91×10⁻⁶, respectively, in both variants.

### Repeating the boundary survey

Use a trusted PyPTO-Lib checkout, a fresh output directory and one interpreter
per model family. The example assumes the library is under `build_output`.
Retry relative imports in separate processes with `--module` and optional
`--import-root` before running the final CSV command. Each module name is
relative to the family. For the low-latency family, prefill modules may
require their `prefill_ops` directory first on the import path. For the Qwen
contract module, use the library root. Count distinct entry names across
reports, preferring a successful capture.

```bash
export PYTHONPATH="$PWD/python:$PWD:${PYTHONPATH:-}"
scan=tests/benchmarks/a5_fixpipe_boundary_scan.py
lib=build_output/pypto-lib
out="$(mktemp -d "$PWD/build_output/fixpipe-boundary.XXXXXXXX")"
for family in "$lib"/models/*/; do
    python "$scan" "$out/boundary" --capture "$lib" "$(basename "$family")"
done
python "$scan" "$out/boundary" "$out/edges.csv"
```

### Repeating the KDA benchmark

Use the captured KDA program above and the trusted library revision. Set
`PTOAS_ROOT`, `PTO_ISA_ROOT` and the CANN environment, then run from the
checkout. Preparation uses the library's profiling templates to bind the
launch arguments. Only the compiled benchmark runs inside TaskQueue.

```bash
source .claude/skills/testing/load-env.sh
bench=tests/benchmarks/a5_fixpipe_device.py
results="$out/kda-device"
python "$bench" "$results" --prepare "$lib" \
    "$out/boundary/glm5_3_flash.kda.prefill_kda_test" || exit 1
for c in kda kda2 heads tail long batch; do
    (cd "$results/$c" && task-submit --device auto --device-num 1 \
        --max-time 140 --timeout 0 --ptoas none \
        --run 'FIXPIPE_TRACE="$PWD/prof" ./build/bench 32 100') || exit 1
    for d in "$results/$c"/prof/PROF_*; do
        msprof --export=on --output="$d" || exit 1
    done
done
python "$bench" "$results"
```

## Earlier GM checkpoint

The existing opt-in `FoldFixpipeStoreCast` pass now handles nearest-even
saturating FP32 and INT32 accumulator stores to INT8 and UINT8 on A5. It also
accepts certain exact constant signed power-of-two scales for FP32.
`enable_fixpipe_store_cast` remains off by default. When enabled on Ascend950,
the pass runs after `CanonicalizeTileSlice` and before `LegalizeTileCast`.
Preserve explicitly authored intermediates, shared uses and platform checks.
See [pass design, numerical evidence and benchmark commands](en/dev/passes/21-fold_fixpipe_store_cast.md).
The last local validation recorded 1,187 Python tests and 10 C++ tests passing.
Earlier physical A5 synthetic projection speedups were 2.04–2.11×.

## Corpus and numerical findings

PyPTO-Lib revision `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f`.
Fresh lowering reached 363 of 440 model entries, all 63 selected examples
across both repositories and 203 of 205 PyPTO system fixtures. Full model
programs contained 596 byte casts, zero eligible byte folds and 19 BF16 folds
at six source locations. Unreached entries failed before the pass.

The independent row-wise investigation found 53 source sites doing row scaling,
nearest-even INT32 conversion, FP16 conversion and truncation to INT8.
There were 430 instances at 49 sites in IR, including five isolated sites.
Only the DSpark prefill indexer at line 628 traced to a local matrix product.
Its scale depends on a reduction over that product. The A5 store accepts a
scalar or per-column scale. Changing orientation alone does not solve the
dependency or scale precision. No row-wise rewrite has been added to the compiler.

Constructing `tile.quant` passed the operator checks at 42 sites (395 instances).
Four other sites have mismatched valid rows and three have insufficient
physical width for a 64-column read. Four sites have source evidence only.
Both the physical A5 and CPU simulator matched the current chain and `tile.quant` on all
32,768 synthetic inputs. Both differed from exact nearest-even rounding of
127x/m on 1,072 values, where m is the positive row maximum of absolute values.
For example, m = 15 and x = 7.5 give 63.499996185302734 in FP32, hence 63
instead of the exact answer 64. This is a stress set, not a model error rate.

## Earlier row-quantization recommendations

1. Prioritize mathematical correctness. Distinguish preserving the declared
   FP32 sequence from implementing an explicitly exact quantization contract.
   Never silently change the rounding contract. The host integer reference
   agreed with rational arithmetic on another 131,072 values.
2. The physical rerun above confirmed reduced scale precision. The CPU simulator retained extra
   FIXPIPE scale precision. The reduced-precision model agreed with all 13,440
   finite comparisons saved from `task_20261216_103612_10461045885`.
3. Evaluate a general SSA-based simplification to `tile.quant` separately from
   FIXPIPE eligibility. Prove equivalence, validate shapes, tails, zero and
   nonfinite handling, then benchmark. Avoid model names and arbitrary size filters.
4. Retain the existing row reduction and vector fallback wherever the necessary
   scale, source memory, layout or numerical proof is missing.

## Saved evidence and reproduction

The [row inventory](assets/a5-fixpipe-quantization/sites.csv) maps each site
to its operands, scale expression, local data flow and operator checks.
The [full survey](assets/a5-fixpipe-quantization/fresh-summary.csv) counts
full programs, repeated specializations, isolated scopes and tests separately.
The [older replay](assets/a5-fixpipe-quantization/replay-summary.csv) overlaps
with these programs and was captured after legalization. Do not sum the two.
The [byte-cast inventory](assets/a5-fixpipe-quantization/byte-sites.csv) covers
all 97 explicit casts. [Fold details](assets/a5-fixpipe-quantization/fresh-folds.csv)
identify the source locations that actually changed.

| Method | Differences from FP32 steps | Differences from exact 127x/m |
| --- | ---: | ---: |
| Explicit chain, A5 and CPU simulator | 0 | 1,072 |
| Vector tile.quant, A5 and CPU simulator | 0 | 1,072 |
| Direct byte cast, A5 and CPU simulator | 2,743 | 3,319 |
| Reduced scale precision, host model | 2,517 | 3,469 |

All rows use the same 32,768 inputs. The host model applies the reduced
coefficient to each row independently, even where a single store could not.
See [reference counts](assets/a5-fixpipe-quantization/exact.json),
[reordered arithmetic](assets/a5-fixpipe-quantization/ordering.json),
[earlier hardware cross-check](assets/a5-fixpipe-quantization/hardware-check.json),
[synthetic timings](assets/a5-fixpipe-quantization/timing.json) and
[failed TaskQueue attempts](assets/a5-fixpipe-quantization/jobs.json).
The prior boundary, timing and repeat jobs were
`task_20261216_110211_1079600529`, `task_20261216_112613_114795431556`
and `task_20261216_112842_11530724446`.

From the branch checkout, follow the repository build instructions and use
this worktree's runtime, bindings, pinned PTO-ISA and compatible PTOAS.
For CPU simulation the runtime must include the A5 simulator libraries.
The following steps run on the host.

```bash
source .claude/skills/testing/load-env.sh
export PYTHONPATH="$PWD/python:$PWD/runtime:$PWD/runtime/python:$PWD:${PYTHONPATH:-}"
export rows=tests/benchmarks/a5_fixpipe_rows.py
mkdir -p build_output
export run_dir="$(mktemp -d "$PWD/build_output/row-quant.XXXXXXXX")"
python "$rows" "$run_dir" prepare
python "$rows" "$run_dir" simulate
python "$rows" "$run_dir" check-sim
```

For the earlier hardware cross-check, optionally pass
`--captures build_output/quant-investigation/complete` to `prepare` when those
matrix captures exist. The exact reference uses an integer quotient and
remainder of the doubled ratio to distinguish a tie from a near tie.
The tested half-integer guard assumes a correctly rounded FP32 division
and multiply with normal finite intermediates. Re-establish that bound for
any alternative division algorithm or fused scale computation.

The previous checkout kept its large, machine-specific data under
`build_output/quant-investigation/`. The original reports are in
`row-math/report.html` and `corpus/report.html`. The Git branch contains
compact results and reusable probes. Raw IR, binaries and logs stay local.
If the serialized corpus survived, scan it with the following command.
On a new machine, capture each program after `CanonicalizeTileSlice` with
the opt-in A5 strategy and serialize it with `ir.serialize_to_file` first.
Select the same library revision and representative input shapes.
The scanner accepts a directory of such files and writes a new CSV.

```bash
python tests/benchmarks/a5_fixpipe_row_scan.py \
    build_output/quant-investigation/corpus/ir "$run_dir/scan.csv"
```

The checkpoint scan covered 638 serialized programs including examples,
system fixtures and isolated replays. It reported 430 matches across 49 IR
locations. The scanner follows local definitions and stops at loads. It
does not prove equivalence across kernels.

### Repeating the physical row probes

Review the local TaskQueue guide first. Build and inspect the kernels on
the host, including the onboard runtime for the pinned PTO-ISA. Run each dispatch separately through TaskQueue. If initialization
fails again, preserve the job ID and stop device work. Do not change the
shared device whitelist, reset devices or bypass the queue.

```bash
python "$rows" "$run_dir" build || exit 1
task-submit --device auto --device-num 1 --max-time 300 --timeout 0 \
    --run 'python "$rows" "$run_dir" dispatch' || exit 1
task-submit --device auto --device-num 1 --max-time 300 --timeout 0 \
    --run 'python "$rows" "$run_dir" dispatch-mixed' || exit 1
python "$rows" "$run_dir" check
```

The device and simulator directories are separate. Record the job IDs,
toolchain, assigned device and results from `device/exact.json`. Compare
against `sim/exact.json` and the saved model before drawing conclusions.
These probes check semantics. Time representative kernels separately.
