# A5 Vec-to-Mat calibration

## Isolated producer work on Ascend950PR

The [operator model](auto-layout-operation-costs.md) separates the producer,
TMOV and transfer. Earlier experiments below report whole-route comparisons
on their respective revisions. Those tables help reproduce the investigations.
They cannot supply prices for individual instructions.

### Measurement protocol

Start with pre-pass IR from `tests/benchmarks/a5_vec_to_mat/producer_sweep.py`.
Force plain and RowPlusOne for both the native producer with TMOV and the
direct register writer. Retain a fifth native-only version. For these isolated
runs disable Cube and remove the FIFO. Load the inputs once and keep them
live across repeats. Give the input, broadcast, flat and packed tiles disjoint
storage. An earlier version allowed reuse of a dead input while repeating the
operation. Its data were discarded.

Time the emitted computation with counter reads and drained endpoints.
Measure a native producer and its dependent copy together. Obtain the
incremental copy cost by subtracting the native-only result. Keep the barrier
between producer and TMOV. For each arm use 30 alternating samples, drop
the first four pairs and divide the difference of medians by 64 − 16.
Repeat with 96 − 32. Use two seeds and three shuffled, mirrored pairs per
seed. Check all logical elements through their physical panel addresses
and guard words after each run. These measurements exclude GM traffic,
Cube operations and FIFO synchronization. The timing includes residual
effects of the isolated loop. It provides a relative scale for estimates.

| Training family | Shapes | TaskQueue job |
| --- | --- | --- |
| FP16 column multiply | 32×32, 32×64, 32×128, 64×96, 64×176, 96×48, 96×192, 96×256, 128×128 | `task_20261215_212536_59004620061` |
| FP32 → FP16 cast, RINT/OFF | 32×48, 32×64, 48×96, 48×192, 64×160, 96×128 | `task_20261215_213347_6032196533` |

All 75 instrumented implementations passed. Use the following nonnegative
least-squares estimates for multiply as a reference. Let `R` count rows,
`G` count 256-byte input chunks per row rounded up, `P` count 32-byte output
panels, and `U` be `P − G` for plain or zero for padded. Use output chunks
for the TMOV. The coefficients are measured in counter ticks.

- Native multiply ≈ `10.94 + R × (3.636 + 0.606 × (G − 1))`.
- Incremental TMOV ≈ `17.51 + R × (1.153 G + 0.577 U)`.
- Direct multiply ≈ `23.55 + R × (0.951 G + 1.126 tail + 0.579 U + 22.34 short)`.
  The fit uses indicators for a masked last chunk and a row shorter than
  half a register. Only two short-row shapes supplied the latter estimate.

The model normalizes one 256-byte copy to two units at the existing
on-chip rate. This gives 0.577 ticks per modeled cycle. It does not measure
the clock frequency. The alternate repeat range gave mean absolute errors
of 0.03, 13.30 and 11.57 ticks respectively on these same shapes. Use the
shared stride term as an approximation. For the cast, the padded direct
implementation took 61.2 ticks for 32×64 against 134.6 for native plus
padded TMOV. At 96×128 it took 783.1 against 269.1. Multiple input chunks
and a masked gather followed by conversion require separate estimates.
The limited data support a coarse work model with uncertainty on unseen
patterns. They give no reason to disable any legal cast.

### Why masked rows can be expensive

For the direct writer, inspect the disassembly of the linked AIV child.
The slow loops showed `SMEM_BAR.VST_VLD` after the strided store. To test
whether this depended on placement, shift only the destination pointer
and its dump by 0, 32, 64, 96, 128 or 256 bytes. Keep the pitch,
input addresses, valid lanes and operations fixed within each comparison.
This experiment used the padded writer. Read the child bytes at dispatch
and compare their hash to the disassembled payload. TaskQueue job
`task_20261215_214249_6191634134` passed all 30 packed and guard checks.
The table shows the change across adjacent 32-byte steps. Differences are
paired means with 95% t half-widths across 12 blocks, in ticks per repeat.

| Writer | Extra gap in bytes | Before → after | Before minus after | In-loop barrier |
| --- | ---: | ---: | ---: | --- |
| Multiply 32×32 | 96 → 128 | 828.03 → 94.56 | 733.47 ± 0.08 | VST_VLD disappears |
| Multiply 96×48 | 32 → 64 | 2418.34 → 210.93 | 2207.41 ± 0.20 | VST_VLD disappears |
| Cast 32×48 | 32 → 64 | 949.26 → 80.01 | 869.25 ± 0.10 | VST_VLD disappears |
| Multiply 32×64 | 0 → 32 | 94.56 → 94.57 | −0.02 ± 0.02 | Neither loop has VST_VLD |
| Cast 96×128 | 32 → 64 | 783.07 → 783.05 | 0.02 ± 0.09 | Both keep VST_VST |

For these generated kernels the barrier disappeared when a full 256-byte
span from the last gather address no longer reached the output. With adjacent
allocations the intervening space includes one broadcast row for add or
multiply and no broadcast row for cast. This explains the short-row term
in the fit and the much costlier partial cast. AutoLayout runs before final
placement. It can estimate the hazard but cannot predict the actual gap
in every program. Keep all legal pitches. Changes to allocation or
synchronization require separate validation. These ratios are specific to
the isolated loop.

### Final model and independent validation

The target uses 30 setup cycles for a pack, two units per 256-byte output
chunk and one unit per additional plain panel within a chunk. Native
column arithmetic uses 19 setup cycles and 6.3 per row plus 1.05 per
additional chunk. A direct writer uses 41 setup cycles and the same plain
panel term. Broadcast work is 1.65 per input chunk plus 1.95 per partial
chunk. Conversion uses two for the first input chunk, 12 per additional
chunk and five for a partial chunk. Add 39 per row for a masked gather
whose register span could reach the output under adjacent placement.
All terms are estimates. Register eligibility and capacity remain separate.

Use the checkout on `native-auto-layout-a5-calibration` based on `5ce31d8c`,
runtime `9302b0346dfc7fcbe209c5ec5f00b045b36cfb50`,
PTO-ISA `01439aa71c1affc1751d60efa55324978bcfc533`, PTOAS v0.80 and
CANN 9.3.0-beta.1. The timing build used the task-local extension
`python/pypto/pypto_core.cpython-312-x86_64-linux-gnu.so` with SHA-256
`0fb3096c70acd35f1b8a5431079b47a53e4159cfbd3a9dcacf38cd7aade50ff1`.
The probe had SHA-256
`9467c91b883360e65fbb76437c03ee093e67e9976deb2609b85866f927fa187a`.
Run with Ascend950, ONBOARD and the PYPTO memory planner. The Ascend950PR
V100 reported software 25.9.0, firmware 9.2.0.103.201 and compatibility
**NOK**. Treat results as local to that stack.

Each FIFO case uses a runtime loop bound of 64, alternating two input
tiles and writing distinct output slices. Check one, 16 and 64 trips
against exact FP32 projections, including sentinel slices and an incorrect
trip-count control. Force each pitch for the native plus pack and register
implementations. Check emitted pitches, helper and transfer counts. All
32 forced AIC/AIV pairs matched their reference hashes. The unforced
programs matched the corresponding forced implementation. The 28 FP16
forced arms also passed an earlier independent packed-byte and guard check
in `task_20261215_211020_54044321366`.

Use seeds 240113 and 411047 with six paired blocks per seed in shuffled
and reversed order. For each arm take the median device wall time of 25
dispatches after ten warmups. Compare the independently measured compiler
choice with the previous choice and the fastest mean among the four forced
arms. The previous implementation is represented by its matching binary.
For BF16 add the reference is S1, where the direct lowering became available.
The identical-binary control repeats the same padded repack. The noise band is symmetric
with radius equal to the largest absolute endpoint of its paired 95%
t interval. Flag a material regression when the lower endpoint of the
new minus previous interval exceeds both the band and 1% of the previous
time. Report paired Fieller intervals for the ratio, conditional on the
observed fastest arm. No timing in the table was used for fitting.

TaskQueue allocated physical card 0 to `task_20261215_221718_66989416122`
and `task_20261215_221846_67281814272`. Times are in µs. Intervals are
95%. A final ×2 indicates two readers of one result.

| Case | Previous → selected | Best forced | Selected / best | Selected − previous | Band ± | Peak Vec bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 mul 64×144 | 84.89 → 84.83 | 84.89 | 0.9994 [0.9957, 1.0030] | -0.05 [-0.36, 0.25] | 0.61 | 37,440 |
| FP16 add 64×144 | 84.36 → 84.50 | 84.36 | 1.0016 [0.9965, 1.0067] | 0.14 [-0.29, 0.57] | 0.49 | 37,440 |
| FP16 mul 64×144 ×2 | 97.42 → 97.73 | 97.42 | 1.0032 [1.0002, 1.0062] | 0.31 [0.02, 0.60] | 0.67 | 37,440 |
| FP16 mul 48×112 | 87.70 → 75.13 | 74.93 | 1.0027 [0.9951, 1.0102] | -12.57 [-13.08, -12.06] | 0.49 | 21,728 → 21,952 |
| FP16 add 80×128 | 103.06 → 76.96 | 76.63 | 1.0044 [0.9971, 1.0117] | -26.10 [-26.56, -25.64] | 0.52 | 41,216 → 41,472 |
| FP16 mul 96×160 ×2 | 154.19 → 100.74 | 100.62 | 1.0012 [0.9986, 1.0038] | -53.45 [-53.79, -53.11] | 0.33 | 61,760 → 62,080 |
| FP16 mul 64×64 | 89.78 → 75.20 | 75.39 | 0.9974 [0.9917, 1.0032] | -14.58 [-15.08, -14.08] | 0.42 | 16,512 → 16,640 |
| BF16 add 48×112 | 87.79 → 75.47 | 75.32 | 1.0019 [0.9969, 1.0070] | -12.32 [-12.68, -11.97] | 0.47 | 21,952 |
| Qwen solve_tril | 510.04 → 511.13 | 507.48 | 1.0072 [1.0050, 1.0094] | 1.09 [-0.18, 2.36] | 0.88 | 98,304 |

All eight FIFO programs selected the fastest forced binary, a padded
register write. Independent measurements of the same binary can give
ratios on either side of one. The three 64×144 controls kept the same
implementation and their differences stayed within the noise band.
The four changed FP16 cases took 14.34–34.66% less time. BF16 add took
14.04% less than S1. The displaced native implementations packed to
plain NZ for shared 96×160 and padded NZ elsewhere. The Vec column shows
the final modeled peak, with the previous peak where both were compared.

Task `task_20261215_214756_6231933883` tested Qwen `solve_tril` with
1,024 tokens from PyPTO-Lib `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f`.
One DM copy supplies two readers and one NM copy supplies one. All three
transfers remain. With seeds 71023 and 56873, rotate the four combinations
of DM and NM pitches, the automatic choice and a baseline repeat in
balanced pairs. All arms matched the model reference and produced
bitwise identical outputs. The S6 build matched every timed AIC/AIV
binary hash. The previous choice used plain DM and padded NM. The new
choice padded both and took 0.72% [0.50%, 0.94%] longer than plain/plain.
Its difference from the previous choice was unresolved. This is a
prediction miss on a complete stage where allocation and scheduling
can also affect time. Keep it as a regression case. No case crossed the
material regression threshold.

Local evidence under `build_output/simple-layout/` includes `protocol.txt`,
`validation-protocol.txt`, `qprotocol.txt`, the runners in `tests/benchmarks/`,
`s6/summary.tsv` and the paired observations in `s6device/paired.json`,
`s6bf/paired.json` and `s4q/solve_tril/paired.json`. On this server submit
all device work with `task-submit --device auto`. Use the granted logical
device and leave `ASCEND_RT_VISIBLE_DEVICES` under queue control.

## Earlier camodel campaign

Run the software camodel for `Ascend950PR_9599` with zero physical cards. Allow up to four hours including setup, collection, checks, and packaging. This campaign tests A5 on-chip Vec-to-Mat handoffs. It does not estimate device runtime or validate an AutoLayout cost table by itself.

## Run on the simulator host

Use the candidate PyPTO checkout, its clean `runtime/pto_isa.pin` revision of PTO-ISA, and the matching CANN package with the 950PR camodel, BiSheng, and BiSheng `llvm-objdump`. CMake and Python 3.10+ are also required. The candidate repository supplies the fixture and the pin. The fixture does not rebuild PyPTO, download packages, or provision tools. The mixed host launcher follows the `raw/camodel/a5mix` wrapper and runtime-linking recipe in `full-layout-sweep-shardB-broadcast-witness-prod-910b2-20261130.tar.gz`. The archive itself is unnecessary when running this checkout.

From the candidate checkout, set `CANN_SET_ENV`, `PTO_ISA_CHECKOUT`, and `CAMPAIGN_OUTPUT` to paths on the simulator host. Use a fresh output path on disk. If setting up the environment has already used part of the four-hour allocation, reduce `--budget-minutes` accordingly.

```bash
source "$CANN_SET_ENV"
source tests/benchmarks/a5_vec_to_mat/sim_env.sh
python -B tests/benchmarks/a5_vec_to_mat/self_check.py
python -B tests/benchmarks/a5_vec_to_mat/sweep.py --plan
python -B tests/benchmarks/a5_vec_to_mat/sweep.py \
  --pto-isa "$PTO_ISA_CHECKOUT" \
  --out "$CAMPAIGN_OUTPUT" \
  --budget-minutes 240 --package-minutes 30
```

The collector checks that the launcher resolves the simulator runtime before starting any process. It saves tool versions, the exact BiSheng and launcher commands, source hashes, the checkout SHA, the ISA pin, binary hashes, split disassembly, raw task-cycle logs, and JSON receipts. Use `--gate-only` for a correctness-only run on 16×16 and 32×128 in both dtypes and protocols. It uses the same runtime and instruction gates. `--objdump` overrides the path when BiSheng's tool lives outside the expected CANN subdirectory. If an SDK changes opcode spelling, use the observed opcode spellings to set `--dma`, `--vec`, and `--cube` before timing. The collector records these patterns and rejects arms without the required instruction and core placement evidence.

## Verify compiler-generated routes

On A5 an unsplit Vec-to-Cube FIFO carries a tile into an NZ Mat slot. A move written directly to Left or Right also includes a Mat-to-operand transfer. AutoLayout resolves the same slot as mixed-kernel lowering and charges the operand transfer once in either spelling. A full, dense single-panel Vec tile can supply the FIFO directly when its backing allocation has the required pitch and alignment. Other readers of that tile still read the original allocation. Route ranking uses the existing measured domains for shape, producer, and use count.

The sweep times hand-forced PTO-ISA entry points. The companion witness runs the candidate's actual generated route with PTOAS v0.79 or newer. With the candidate's Python build dependencies installed, build its extension and native solver from the same checkout. Set `CAMPAIGN_BUILD` to a disk-backed build directory, `BUILD_WORKERS` to the worker count selected for the simulator host, and `WITNESS_OUTPUT` to a fresh parent path. Use the Python interpreter and PTOAS path for this build.

```bash
cmake -S . -B "$CAMPAIGN_BUILD" -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$CAMPAIGN_BUILD" --target pypto_core auto_layout_solver --parallel "$BUILD_WORKERS"
export PYTHONPATH="$PWD/python:$PWD/runtime:$PWD/runtime/python:${PYTHONPATH:-}"
NATIVE_SOLVER="$CAMPAIGN_BUILD/tests/ut/cpp/auto_layout_solver"
```

A representative generated witness is:

```bash
python -B tests/benchmarks/a5_vec_to_mat/compiler_witness.py \
  --solver "$NATIVE_SOLVER" --pto-isa "$PTO_ISA_CHECKOUT" \
  --protocol mixed-fifo --force-route padded --dtype bf16 --rows 32 --cols 128 \
  --out "$WITNESS_OUTPUT/mixed-fifo-bf16-32x128-padded"
```

Run both `aiv-insert` and `mixed-fifo` in FP16 and BF16. Force `direct`, `plain`, and `padded` at 16×16 and 32×128. The wider `direct` request must return `expected_rejection` before emission. Keep the remaining generated receipts separate from the timing ledger. The script forces the route at the candidate's native AutoLayout boundary, runs its normal downstream passes and PTOAS, checks the emitted shape, layout and instructions, then runs the generated device function with an exact column-permutation RHS. The explicit witness additionally checks physical Mat bytes and guards using the Cube observer. Unsplit FIFO coverage does not establish legality for row-split or column-split fallback paths. Count setup and witness time against the same four-hour campaign allocation.

## Forced routes

| Route | Vec producer | Mat destination |
| ----- | ------------ | --------------- |
| Direct | Flat row-major | One 16-column NZ panel. Both source and destination parent have 16 columns. |
| Plain NZ | `TMOV` from flat row-major to Vec NZ | Ordinary NZ panel pitch |
| RowPlusOne NZ | `TMOV` from flat row-major to Vec NZ with one 32-byte pad row per panel | Ordinary NZ, skipping the Vec pad rows |

Explicit runs issue `TINSERT` from AIV0 and signal each destination to the Cube with distinct intra-block flags. FIFO runs issue `TPUSH` to a four-slot Mat FIFO on AIV0, followed by `TPOP` and `TFREE` on the Cube. Fanout N means one shared Vec source or repack followed by N completed handoffs to disjoint Mat destinations. The slots use a guarded physical pitch and do not wrap inside the tested fanouts. Each arm has a separate compiled entry point.

Each guarded correctness launch starts with a poisoned L1 payload and distinct left and right guards around every destination. AIC reads back all physical L1 spans and performs an exact identity matmul from each destination. A host oracle enumerates the logical coordinates in NZ order independently of the kernel and compares every two-byte element of L1, every L1 guard, every FP32 Cube result, all GM guards, and the original read-only payloads. Each source tile uses distinct exact dyadic values so a row, panel, or within-panel permutation changes the result. The negative control corrupts one golden byte and requires the launcher to reject it at the expected byte. Failed byte, instruction, runtime-link, and launch gates are recorded as unverified.

A separate BF16 16×16 FIFO correctness witness sends six distinct packets through four slots. The Cube snapshots every packet and its slot guards before returning the FIFO credit. The last two packets reuse the first two slots. This detects an early release or stale slot while leaving the fixed-fanout timing matrix unchanged.

## Matrix and rankings

| Split | Rows × columns | Fanout |
| ----- | -------------- | ------ |
| Training | 16×16, 64×16, 16×64, 32×32, 32×128, 64×64 | 1, 4 |
| Holdout and confirmation | 48×16, 64×32, 64×128, 128×64 | 1, 2, 4 |

Use FP16 and BF16 in both splits, with explicit and FIFO runs for each legal route. A timing group has two independent processes per arm, reversed order in the second process, and an independent same-binary plain-NZ control in each order. Each process records two warmups and four steady samples by default. The clock is the simulator's paired `TASK_BEGIN` and `TASK_DONE` counter for the submitted mixed kernel. One task covers all N destinations. The collector verifies the exact output and destination count in the first and last launch and reports the raw warm and steady samples.

The end-to-end comparison includes source GM load, Vec repack where present, the handoff, and actual Cube readers. The transfer comparison preloads the route's physical Vec representation, then follows the same handoff and Cube path. Its cycles include the input load and Cube consumers. The Vec repack comparison uses matching input load and physical output store against a prepacked control. It reports paired cycle differences, including the cost of scheduling the repack in this fixture. None of the component contrasts is an isolated hardware pipeline latency. Preserve all contrasts and test the model on the end-to-end ranks.

Fit repack cycles by nonnegative least squares using the paired repack controls. Estimate the per-destination insert contrast versus plain NZ from matched fanouts 1 and 4 in the transfer runs. The common absolute insert cost is confounded with the Cube reader and remains unspecified. Predict route differences using one shared repack plus the fanout times the insert contrast. Freeze the component coefficients, training input hashes and predictions before running any holdout launches. Report pairwise rank and winner agreement, with ties based on same-binary control noise. Confirmation uses independent new processes and input seeds and reverses case order. Keep partial and unverified groups explicit if the budget expires. A missing arm, tie, or disagreement in fresh confirmation cannot establish a winner.

The default measurement window assigns cumulative deadlines at 55% for training, 78% for holdout, and 95% for confirmation. Remaining time can collect holdout repack and transfer comparisons. Earlier stages can carry unused time forward. Packaging has a separate reserve. `plan.json` and the ledger identify planned versus recorded groups.

Return the checksummed archive and its elapsed time. Summarize passed and missing gates, measured groups and measured rank disagreements, same-binary control variation, decisive holdout agreement, and confirmation. Preserve the external blocker if the compiler, runtime, or simulator logs cannot verify an arm.

The archive starts with `status.json`, `ledger.jsonl`, and `plan.json`. Its `archive_manifest.json` lists per-file SHA-256 values, omissions, and dependencies needed for replay. The collector reopens and verifies the archive before publishing it. Verify a transferred copy with `python -B tests/benchmarks/a5_vec_to_mat/sweep.py --verify-archive /path/to/campaign.tar.gz`.

## AutoLayout route scores

On Ascend950, a single full-tile handoff of an FP16 or BF16 row-major Vec source can use whole-route scores from the 950PR software camodel. The source must have a single read in its definition's execution domain, with equal source and Mat shapes and zero destination offset. Both explicit AIV insert and mixed FIFO use the same fit. The scores are relative cycles for the complete route. Charging the repack again would count it twice.

| Full tile | Direct ND insert | Plain NZ repack and insert | RowPlusOne NZ repack and insert |
| --------- | ---------------: | -------------------------: | ------------------------------: |
| One 16-column panel | 0 | 18.17 + 1.072 × rows | 18.17 + 1.072 × rows |
| Two or more 16-column panels | Ineligible | 0.501 × rows × (columns/16 − 1) | 0 |

The fit uses full tiles with dimensions divisible by 16. The original single-panel sweep covered 16–64 rows. Its multi-panel range covered widths of 32, 64 and 128 columns, up to 128 rows and 8,192 elements. The solver labels costs outside these geometry bounds as extrapolated. Target instruction legality and live Vec allocation sizes determine which alternatives can be emitted. The measured width effect is a route-level contrast. It does not identify which instruction or bank contributed the cycles.

The resumed 950PR campaign at `d1928ba5` (archive SHA-256 `5a77e2c4ce8e348b8d5621c9aefa9cf09e42539c9cddf2fefeba62f319a9dedf`) supplies the fit. In `scores/training-rankings.json`, select fanout one and pool both protocols and dtypes. Fit plain minus direct against an intercept and row count on six one-panel groups. At greater widths, fit plain minus padded through the origin against rows × (panels − 1) on four groups. The one-panel table treats both packed routes alike. Sixteen single-consumer groups from the archived holdout agree on the fastest route. The form of this fit was chosen after the rankings were known.

Shared handoffs outside the measured device groups use separate component prices when supplied. The component calibration fits repacks against an intercept, vector iterations (rows × ceil(columns/128)) and active 32-byte blocks (rows × columns/16). Its padded insert contrast uses the number of source gaps (columns/16 − 1). Single-consumer timings do not establish those component coefficients.

### Physical 950PR repack rankings

For a full-window load into Vec, the solver can compare plain and padded repacking when all readers are distinct Mat handoffs in the source's basic block. Multiple consumers share one copy. The same sharing proof applies to fresh computed Vec tiles. For these groups, the compiler leaves the plain-versus-padded comparison tied unless it has applicable prices. Its lifetime extends through the last reader. Epochs count uses inside the dispatch, independently of external weight reuse. Examples at three measured lengths follow.

| Ordinary source | Protocol | Fanout | Preferred repack at 1 / 16 / 64 epochs |
| --------------- | -------- | ------ | -------------------------------------- |
| BF16 32×64 | FIFO | 1 | tie / padded / plain |
| BF16 32×64 | Explicit insert | 1 | tie / padded / padded |
| BF16 32×64 | Both | 4 | padded / padded / padded |
| BF16 64×64 | FIFO | 1 or 4 | padded / padded / padded |
| BF16 64×64 | Explicit insert | 1 | padded / padded / padded |
| BF16 64×64 | Explicit insert | 4 | padded / tie / tie |
| BF16 48×64 | Explicit insert | 4 | padded / padded / tie |
| FP16 64×64 | FIFO | 1 or 4 | padded / padded / padded |

The physical model uses the paired full-route samples from the December 5 archives `40cb83d256e18eb614b38b09a33fdf9eb167558a77db38461f1825c2dc5a9c62` and `704e0ca1c6f6c64faa9192ebf4b13872805aa0ab14980c9965ac270f891e96c8`. For each length (1, 16 and 64), take the median per arm within each accepted block, then average the eight paired plain-minus-padded differences in ns. The uncertainty is the paired 95% t half-width plus the absolute mean and 95% half-width of the same-binary control. Values are rounded to 0.1 ns.

For a known loop length, start with the first-handoff difference and accumulate the average incremental difference over epochs 2–16 and 17–64. Longer loops extrapolate the last segment with growing uncertainty. Unknown lengths give a tie. For off-grid fanout or geometry, use the most specific profiles for the same dtype and protocol, prioritizing exact geometry, then exact fanout. Require their directions to agree outside uncertainty before preferring a layout. A single read at one epoch with no matching physical profile uses the single-use geometry estimate. An unresolved comparison exposes both legal repacks, prefers plain on a tie and still allows the capacity solver to choose. These predictions outside the measured points have no independent timing validation.

For a straight-line, fully active FP32-to-BF16 register cast followed by a reshape and one mixed-FIFO handoff, the 950PR measurements cover 16, 32, 48 and 64 rows at widths 64 and 128, plus 32×192. Each shape was tested at 1, 16 and 64 epochs. The frozen physical-device fit estimates the time saved by padded repacking over plain repacking in ns as `(epochs - 1) * stores * (0.84525 + 0.14425 * panels)`, with 64 lanes per store and 16 columns per panel. The training same-object band is `328.845 + (epochs - 1) * 7.768` ns. First use ties. The extended sweep at 64×64, 64×128 and 32×192 confirmed the padded route at 16 and 64 epochs. At 32×192 and 64 epochs the fit predicted a 15.58 µs saving across the sequence and the device measured 11.94 µs. The solver uses the direction of the difference. Other aligned shapes and known positive trip counts use the same fit as an extrapolation. For a symbolic trip count, all four proven routes remain available in stable tie order.

For an exclusive, fully overwritten destination the compiler also offers plain and RowPlusOne NZ register writes. It ranks all four implementations with the frozen physical-device contrasts from `inputs/refit.json` in archive `dc6667dbde9ae914ea76674c5a75ba0c2c1fa72b3579faad92046c11ffd781a4`. Routes within the same-object band of the fastest available estimate use the stable order plain repack, padded repack, direct plain, direct padded. A direct write uses one UB allocation from the producer through the handoff. Its block stride is the row count for plain NZ and the row count plus one for RowPlusOne. The latter reserves an additional 32 bytes per panel.

The device model orders equivalent legal repack configurations, with plain first on a tie. For a shared handoff group, the solver selects one common repack before checking UB capacity. Capacity repair can switch the whole group to plain NZ if the padded copy does not fit. Both retain their allocation requirements. These local contrasts add no absolute cycles to the global objective. FP8, unmeasured fanouts and dynamic trip counts have no device price from this campaign.

### Four explicit BF16 inserts on 950PR

The December 14, 2026 comparison found an interaction between Cube credit returns and Vector scheduling. Changing GM reuse alone preserved the winner at 64×64 and 64 epochs. A group credit follows all four Cube consumers. Per-slot credits follow each consumer and allow earlier reuse. In both modes the last epoch returns no credits. Each epoch loads one BF16 tile, shares one ND-to-NZ TMOV across four TINSERTs and multiplies each Mat slot by the same identity matrix with FP32 output.

In the handwritten loop, MTE3 completes all inserts before MTE2 begins the next load. Reuse alternates two input addresses and overwrites each output. Streaming gives every epoch distinct input and output addresses with the same alternating data. Separate checks captured every output and packed image, including padding, and checked final Mat bytes and guards. The shortened loop produced the expected distinct result for one fewer epoch.

Each entry is the mean paired **plain minus RowPlusOne** time in ns per mixed dispatch, with a 95% t interval (11 degrees of freedom). Each seed (3181 and 9241) contributed six alternating AB/BA blocks. Each arm used five warmups and the median of 21 individual ACL event timings. An interleaved plain/plain pair used the same binary and loop length. The predeclared symmetric band has radius equal to the absolute control mean plus its 95% half-width. A winner requires the whole interval beyond that band. Positive favors padding. We crossed the GM and credit settings after the two 64-epoch endpoints disagreed. Before testing 48 rows we predicted padded for reuse/group and plain for stream/slot. Only the second prediction resolved.

| Rows | GM | Credit | Epochs | Plain ns | Padded ns | Δ ns [95% CI] | Band ±ns | Winner |
| ---- | --- | ------ | ------ | -------- | --------- | ------------- | -------- | ------ |
| 64 | reuse | group | 16 | 27584.0 | 27506.3 | 77.7 [43.3, 112.0] | 61.7 | unresolved |
| 64 | reuse | group | 64 | 100555.2 | 100433.7 | 121.6 [93.8, 149.3] | 53.2 | padded |
| 64 | reuse | slot | 16 | 27060.6 | 27222.8 | -162.2 [-191.9, -132.6] | 27.9 | plain |
| 64 | reuse | slot | 64 | 97674.4 | 98560.4 | -886.0 [-998.5, -773.5] | 27.0 | plain |
| 64 | stream | group | 16 | 27466.0 | 27347.8 | 118.2 [29.0, 207.5] | 66.2 | unresolved |
| 64 | stream | group | 64 | 100591.5 | 100481.8 | 109.7 [84.9, 134.4] | 50.3 | padded |
| 64 | stream | slot | 16 | 27032.6 | 27204.7 | -172.1 [-203.7, -140.4] | 39.1 | plain |
| 64 | stream | slot | 64 | 97175.7 | 98232.5 | -1056.8 [-1120.8, -992.7] | 51.8 | plain |
| 48 | reuse | group | 64 | 90370.7 | 90308.6 | 62.1 [33.7, 90.4] | 76.7 | unresolved |
| 48 | stream | slot | 64 | 87851.2 | 88347.3 | -496.1 [-533.4, -458.7] | 48.3 | plain |

#### Replay of the emitted loop

For fresh seeds 17011 and 50951 we wrapped the 64×64, 64-epoch compiler AIV loop with the same Cube protocol and checks. Unforced C++ matched forced plain exactly. Forced padding changed only pitch types and corresponding names. The emitted loop protects the packed buffer with MTE3 → V and the input with V → MTE2, allowing the next load to overlap inserts. Contrary to our per-slot prediction, padding won all four comparisons. Adding only the handwritten MTE3 → MTE2 fence to both arms restored both per-slot reversals as predicted. The table gives mean times in ns, the selected time divided by the fastest mean, and the paired 95% Fieller interval for plain/padded. The serial rows are a scheduling sensitivity check.

| Loop | GM | Credit | Plain | Padded | Δ ns [95% CI] | Band ±ns | Winner | Selected/fastest | Plain/padded 95% CI |
| ---- | --- | ------ | ----- | ------ | ------------- | -------- | ------ | ---------------- | ------------------- |
| emitted | reuse | group | 101419.3 | 101336.3 | 83.0 [51.7, 114.3] | 33.3 | padded | 1.000819 | [1.000511, 1.001127] |
| emitted | reuse | slot | 98322.7 | 98187.3 | 135.3 [103.5, 167.2] | 40.7 | padded | 1.001378 | [1.001054, 1.001703] |
| emitted | stream | group | 100630.2 | 100550.6 | 79.6 [44.4, 114.8] | 24.8 | padded | 1.000791 | [1.000441, 1.001142] |
| emitted | stream | slot | 98747.7 | 98564.4 | 183.3 [147.1, 219.4] | 42.0 | padded | 1.001859 | [1.001491, 1.002227] |
| serial | reuse | group | 100606.2 | 100500.6 | 105.7 [81.8, 129.5] | 42.1 | padded | 1.001051 | [1.000815, 1.001287] |
| serial | reuse | slot | 97980.1 | 98990.7 | -1010.6 [-1041.0, -980.2] | 71.1 | plain | 1.000000 | [0.989464, 0.990117] |
| serial | stream | group | 100819.3 | 100727.8 | 91.4 [27.0, 155.9] | 226.7 | unresolved | 1.000908 | [1.000268, 1.001548] |
| serial | stream | slot | 97474.3 | 98509.9 | -1035.7 [-1079.9, -991.5] | 54.6 | plain | 1.000000 | [0.989049, 0.989925] |

#### Compiler decision

`extractor.cpp` proves full-window loads and distinct same-block readers. It passes protocol, dtype, geometry, fanout and epochs to `VecToMatDeviceRanking::Ordinary`. The external Cube credits and later PTOAS fences are unavailable there. A GM access pattern cannot distinguish the outcomes. For ordinary BF16 explicit inserts with four readers, tie at 64×64 from 16 epochs and 48×64 from 64 epochs. This conservatively extends uncertainty between and beyond disputed samples. Shorter lengths retain the previous fit. FIFO, register producers, other geometries and fanouts keep their existing rules.

Plain wins the stable tie. On the measured emitted schedule this costs 0.08–0.19% versus padding. On serialized per-slot replay it avoids about 1% overhead. Both pitches remain feasible. The 64×64 source occupies 8192 bytes of UB and the single shared packed copy costs 8192 or 8320 bytes (pitch 64 or 65). For 48 rows those sizes are 6144 and 6144 or 6272 bytes (pitch 48 or 49). Four transfers remain. A schedule-aware preference would require proving both dependencies before selection.

#### Comparable operation costs

With pypto-lib `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f`, the off-card probe compared 16 Qwen specializations at T_DYN=1024 and one MTP block in separate processes. Across 1545 component records, `--apply-comparable-operation-costs` changed 65 prices, all in single-configuration domains. All site selections and serialized writebacks matched the ordinary pass. These inputs overlap. The Qwen anchors retained two direct padded register writes in `wy_fast` and the padded split-gather repack in `chunk_o`. Their emitted code matched the baseline.

The 32×128 FP32 to BF16 MTP cast emits RINT with saturation off (unknown lowering, fitted BF16 profile requires saturation on). Forcing native padded repacks in `wy_fast` exposes two multirow FP16 TCOLEXPANDMUL operations with a row loop absent from the pinned profile. Keep both gaps unpriced. Find competing configurations with matched lowering and a changed assignment before measuring another operation cost on hardware.

#### Reproduction on hardware

The task-local build used compiler baseline `0e7619ae3` plus the documentation handoff `c9d561216` and the ranking change above, runtime `9302b0346`, PTO-ISA `01439aa71`, PTOAS 0.80, CANN 9.3.0-beta.1 and BiSheng 15.0.5. Compiles used Ascend950, ONBOARD, AutoLayout and the PYPTO planner. All five queued jobs ran on physical card 0, Ascend950PR_957b, PCIe `0000:07:00.0`, software 25.9.0 and firmware 9.2.0.103.201. The board reported `Compatibility NOK` despite passing the checks. Revalidate on a matched stack before generalizing.

From the checkout with the CANN environment, TaskQueue, pinned PTO-ISA and local compiler configured, use a fresh directory. Build both shapes off-card and verify ACL linkage. Only the queued command accesses a device.

```bash
source .claude/skills/testing/load-env.sh
kit=tests/benchmarks/a5_vec_to_mat/onboard
out="$PWD/build_output/v2m-new"
solver="$PWD/build/tests/ut/cpp/auto_layout_solver"
build_v2m() {
  cmake -S "$kit" -B "$out/$1" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$(command -v bisheng)" -DPTOISA="$PTO_ISA_ROOT" \
    -DOBJDUMP="$(command -v llvm-objdump)" -DROWS="$2" "${@:3}" &&
  cmake --build "$out/$1" --parallel "$PYPTO_BUILD_JOBS" &&
  ldd "$out/$1/v2m"
}
build_v2m b64 64
build_v2m b48 48
measure_v2m() {
  python "$kit/experiment.py" prepare "$out" "$@" &&
  task-submit --device auto --run "source .claude/skills/testing/load-env.sh && python $kit/experiment.py run '$out' $*" &&
  python "$kit/experiment.py" report "$out" "$@"
}
measure_v2m diagonal
```

After checking the endpoints, use `measure_v2m cross` and record a prediction before `measure_v2m holdout`. For the replay, stage both GM patterns and inspect `replay.inc`, `cube.asm` and `vec.asm` before booking. Compare the Cube instructions through termination and the Vector caller and ND-to-NZ helper, including the VSSTB.b16 stride. Preserve each binary and SHA-256 digest alongside the logs. To probe production cases, use `python "$kit/emit.py" "$out/wy_fast" "$solver" --model wy_fast` with pypto-lib under `build_output/pypto-lib`. Change the model and output directory together.

```bash
for gm in reuse stream
do
  opts=()
  if [ "$gm" = stream ]; then opts+=(--streamed); fi
  python "$kit/emit.py" "$out/$gm-selected" "$solver" "${opts[@]}"
  for route in plain row-plus-one
  do
    python "$kit/emit.py" "$out/$gm-$route" "$solver" "${opts[@]}" --force "$route"
  done
done
python "$kit/stage.py" "$out"
python "$kit/stage.py" "$out" --serial
for v in replay serial
do
  for i in 0 1
  do
    build_v2m "$v$i" 64 -DREPLAY="$out/$v$i" -DSTREAMED="$i"
  done
done
```

Run `measure_v2m diagonal --variant replay --seeds 17011 50951` and repeat for `cross`. Freeze the sensitivity prediction before repeating both phases with `--variant serial`. The comparison covers the explicit AIV leaf inside a mixed harness. It does not time a complete model.

### Proving an existing FIFO source

An unsplit one-panel A5 push may use the existing flat Vec allocation when the live descriptor spans the whole tile, the backing has dense aligned rows, and every lane has been initialized. The analysis follows bare aliases and descriptor updates separately from storage writes. A fresh fillpad covers its destination when the source's current data window is initialized and the fill establishes the fringe. Widening a descriptor by itself leaves the initialization footprint unchanged. Unknown views and slot geometry can exclude direct reads while the ordinary backend transfer remains available.

Extraction, mixed expansion, and PTO emission verify the current IR. The analysis tracks descriptor validity and initialized storage separately. A write through a flattened alias invalidates the same backing. Straight-line code uses a hash table. Branches share unchanged storage states and retain the initialized rectangle and descriptor information common to both exits. Loop analysis visits the body once and accounts for aliases carried across iterations. For an explicit BF16 NZ insert, a symbolic destination row can reach lowering. The offset-specific calibration table requires known coordinates.

Register pricing uses the same alternatives with and without calibration. When a device comparison supplies only an ordering, the compared routes share the analytical transfer plus plain repack estimate. Device order resolves the tie. The score is in estimated cycles, and the ranking retains its ordinal provenance.

### Partial windows in explicit Vec-to-Mat inserts

An explicit A5 AIV BF16 insert can share a plain NZ repack when the source
has a proved initialized dense backing, full valid rows, and a shorter
static valid width in complete 32-byte panels. The source must have
aligned physical rows and columns. The static Mat offset must fit the
source's physical box inside the full target. The proof excludes backing
aliases, validity edits and transfers with a split or explicit pipe
protocol. The compiler prices this path analytically and charges one
shared repack plus each transfer.

The generated Vec move preserves both the physical dimensions and the
shorter valid width. For 64×64 storage with [64, 48] validity, TMOV writes
three panels with a physical pitch of 64 blocks and TINSERT reads those
same panels. The fourth panel remains outside the transfer window. The
original Vec allocation and the shared NZ copy use 16,384 bytes in the
fixture. With multiple panels,
ND-to-NZ TMOV can use the rounded valid row count as its pitch, while plain
NZ TINSERT advances by the physical row count. The shorter-row hardware
control read poison in the second panel. Masked or symbolic columns,
partial FP16 sources, RowPlusOne and partial MX payloads retain their existing
lowering.

The 64×64 reference used one authored plain NZ move for [64, 48] validity
and four Mat destinations. TaskQueue job
`task_20261215_115721_2161636095` used Ascend950PR physical card 2.
All four seed and credit-order combinations passed exact checks of packed
UB bytes, unused panel poison, untouched Mat columns, guards and Cube
outputs across 64 epochs. Compiler-generated width 16, 32, and 48 controls
emit one repack and four inserts with the expected static descriptors.
The compiler-generated 48-column case passed all four exact checks in
job `task_20261215_125225_25989820413` on physical card 2. The mixed
device binary's SHA-256 matched the authored reference in
`build_output/accept-layout/pre23/hand/`.
These checks establish correctness for the tested window and supply no
new timing coefficients.

When exactly one 16-column BF16 panel is valid, TMOV and TINSERT use the
same first-panel address even if the valid row count is shorter than the
physical tile. Static rows or a symbolic row expression qualify when the
compiler proves a positive multiple of 16 within the physical row count.
The integer proof follows actual scalar definitions and loop indices with
known nonnegative bounds and a positive step. It checks each intermediate
for overflow and excludes unknown parameters and mutable descriptor
windows. PTO code generation checks the final emitted row expression
against the same proof. The NZ copy keeps the static physical dimensions,
and peak Vec storage includes both physical allocations. For example, the
compiler can use `16 * ((epoch % 4) + 1)` valid rows on 64×64 storage
and `32 * ((epoch % 4) + 1)` on 128×64 storage. These cases require
16,384 and 32,768 bytes respectively regardless of the loop iteration.

Authored one-panel references passed exact packed-byte, guard and output
checks in TaskQueue jobs `task_20261215_120623_22124727128` (physical
card 1, 64×64) and `task_20261215_123010_24017628144` (physical card 0,
128×64). Archives are under
`build_output/accept-layout/pre24one/partial_hand/` and
`build_output/accept-layout/pre24big/hand/`. The multi-panel reference
in `build_output/accept-layout/pre24/partial_hand/` failed at epoch 0,
column 16, in job `task_20261215_120529_22039320274` on physical card 3.
These geometry controls use the analytical model without a measured ranking.
Compiler-generated versions of both one-panel cases ran in TaskQueue job
`task_20261215_125716_26412330293` on physical card 2. Both device libraries
matched their respective authored references byte for byte. All eight
geometry, seed and credit-order combinations passed exact checks through
64 epochs.

### GM matrix views with leading singleton axes

An ordinary read-only input offered under `InputLayoutPolicy` can select
NZ through an in-core view that drops only leading singleton axes. The
input and view must describe the same complete aligned trailing matrix
with dense storage and the same dtype. All uses share one storage decision.
Blocking folds the logical prefix to a single physical batch and removes
the identity view. The public input retains its original rank and shape.
The existing input-preparation path packs its trailing matrix if the
selected device representation is NZ. Strided windows, changed matrix
coordinates, opaque consumers and mutable aliases retain their existing
restrictions. Distributed layout selection keeps its existing policy.

Off-card Ascend910 and Ascend950 compiles covered logical ranks 2–5,
non-square matrices, and the opt-in and layout exclusions. For 64×64 FP32,
the four promoted Ascend950 ranks emitted identical AIC binaries. TaskQueue
job `task_20261215_130539_27179817284` on physical card 0 passed all ten
exact GEMM comparisons against CPU results for the original rank-3 ND arm
and the four NZ ranks with seeds 54373 and 92339.

The original input shape was [1, 64, 64], and each dispatch reused the weight
128 times. The device wall-time comparison excluded input preparation and
used 12 balanced paired blocks, 25 timed samples and 10 warmups per arm.
Original ND took 686.584 µs and selected NZ took 688.272 µs, a ratio of
1.00246 to the fastest measured route. The paired NZ-minus-ND difference
was 1.687 µs [0.572, 2.803] with a symmetric 2.016 µs control band. The
timings were unresolved. Evidence is in `build_output/accept-layout/p25b/`.

### Writing NZ in the vector producer

AutoLayout can consider an outlined FP16 or BF16 producer that writes NZ
directly. The compiler requires a private, fully valid tile, one call site
and one following Mat handoff. Each recognized register store starts on a
16-column boundary and stays within one logical row. Constant stores and
bounded affine stores in a single sequential loop must cover each logical
element exactly once. The compiler rejects a destination alias that escapes
or is read with the original layout. A proven passthrough tile carry becomes
a reference to the same UB allocation in the emitted VF loop. A separate
repack requires a second allocation and a conversion after the producer runs.

The solver enumerates each producer implementation that can supply the handoff.
When the required component prices exist, it compares the block-strided store and
insert with the contiguous store, repack and insert. Store prices depend on the
register lane count and the stride in 32-byte blocks. A missing producer contrast
leaves the direct implementation tied with its same-pitch native alternative.
Each implementation still has its own allocation footprint. The probe can force
a route to test its writeback and measure that contrast.

For a camodel comparison, start with the same BF16 register-cast program
before AutoLayout. Run `auto_layout_solver force-vec-to-mat` with
`register-nz`, `plain`, and `row-plus-one`, then run the production suffix
and PTOAS for each arm. The proven flat-cast FIFO family also accepts `register-row-plus-one`. Compare completed task cycles in both protocols
with the same input, cast, Mat destination and Cube reader. Verify the full
Mat payload and Cube output before using cycles. This comparison ranks the
complete routes. Separate matched controls are required to fit store,
repack and insert costs.

## First production acceptance case for the direct producer

Use pypto-lib's DeepSeek V4 Flash MTP prefill entry `prefill_fwd.l3_prefill_fwd`. The reference revision is `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f`. In `prefill_sparse_attn.py`, the mixed kernel `native_hca_raw_qk_pv` computes masked FP32 probabilities. The row sum consumes the FP32 tile; PV consumes its 32×128 BF16 cast with round-to-nearest (`rint`).

Compile the entry with `Ascend950`, two logical ranks, fixed external layouts and `OptimizationStrategy.AutoLayoutIntermediates`. Enable PTOAS. Inspect `next_levels/_prefill_request/ptoas/native_hca_raw_qk_pv.pto` and the corresponding AIV and AIC generated sources.

```bash
PYTHONPATH="$PYPTO_LIB_ROOT/models/deepseek_v4_flash_mtp:$PYPTO_LIB_ROOT:${PYTHONPATH:-}" python - <<'PYTHON'
from pypto import backend, ir
from pypto._target import ExecutionMode

backend.set_backend_type(backend.BackendType.Ascend950)
from prefill_fwd import l3_prefill_fwd

ir.compile(l3_prefill_fwd.specialize(), output_dir="build/mtp-prefill-a5",
           backend_type=backend.BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD,
           strategy=ir.OptimizationStrategy.AutoLayoutIntermediates,
           distributed_config=ir.DistributedConfig(device_ids=[0, 1]), dump_passes=False)
PYTHON
```

1. Trace the FP32 input of the row sum to the input of the BF16 conversion. Preserve the mask, rounding and FP32 row sum.
2. Trace the converted bytes to the Vec-to-Cube FIFO push and the matching Mat pop that feeds PV's left operand. The repack baseline writes a flat BF16 tile, moves it into a second NZ tile and pushes the latter. A padded push alone is compatible with this baseline.
3. Accept a direct producer when its stores target the FIFO source backing, with the pitch required by the selected NZ descriptor, and the separate flat-to-NZ move disappears on that edge. For 32 rows, plain and RowPlusOne pitches are respectively 32 and 33 blocks of 32 bytes. Inspect the outlined helper when the producer uses register stores.
4. For device acceptance, compare masked row sums and the PV output with an independent reference on identical inputs. Record generated-code acceptance, numerical agreement and paired kernel latency separately. A forced route only establishes feasibility.

At the reference pypto-lib revision the unforced compiler emits `TROWSUM` and `TCVT` from the same FP32 tile, followed by `TMOV` into the RowPlusOne buffer and `TPUSH`. This establishes the separate-repack baseline for this kernel.

In DeepSeek MTP prefill, `staged_swa_qk_pv` starts with an ordinary 32×128 FP32-to-BF16 `tile.cast` in RINT mode. A5 AutoLayout offers four implementations at its unsplit FIFO handoff. The two native implementations run TCVT and repack to plain or RowPlusOne NZ. The other two generate a vector function that converts the FP32 values and stores BF16 blocks directly at the selected NZ pitch. The FP32 source remains available to the row sum. Only the converted result must have a single reader. The generated function loops over rows and uses a predicated indexed load for a short final register.

The direct implementation requires full static windows, a dense Vec input, an independently allocated result and the supported register conversion (FP32 to BF16 or FP16, RINT, saturation off). Alignment and pitch limits come from the NZ handoff and block-strided store. The device fit for an existing register producer omits the cost of replacing TCVT with a VF. A direct handoff requires the cast to have a compatible producer configuration. The solver enforces this on the value connecting the two operations. A conversion inserted after the cast cannot satisfy that requirement. Compare all four on the same production input, including BF16 rounding, padding and the downstream PV output.

A full-window `tile.col_expand_mul` can also produce the FIFO payload directly. The matrix and its single broadcast row must be dense, read-only FP16 or BF16 inputs of the same dtype, and the product must feed only the handoff. The helper reuses each scale vector across rows and writes the products into plain or RowPlusOne NZ. Inputs may have other readers. The allocator retains the matrix through its last use, including a second multiply with another scale row as in Qwen GDN `wy_fast`. Both direct writes compete with native multiply plus repack in ordinary search. Ranking a direct write ahead of its same-pitch repack on cost requires a model for replacing the native multiply with the register helper.

For FP16 and BF16 `tile.col_expand_add` on an unsplit FIFO, the same full-window and
single-reader proofs admit one VF that writes either NZ pitch directly. It
loads each broadcast chunk once and emits the same zeroing VADD as the
native instruction. At width 144 the final chunk gathers 16 active lanes
from each input, adds those lanes, and writes one full 32-byte panel. For
row `r` and panel `p`, the store starts at element
`p * pitch * 16 + r * 16`, with `pitch` equal to the row count or the row
count plus one. Masked validity windows, partial panels, other dtypes, and
split gathers keep their previous lowering.
The [simplification work](auto-layout-cost-simplification.md) removed a
redundant FP16 guard. A 48×112 BF16 input exercises seven complete panels
and a masked vector tail. On a physical 950PR the unforced program and all
four forced implementations agreed exactly with the CPU reference at 1, 16
and 64 iterations for two seeds. These dimensions exercise the capability
and do not restrict selection.

A single 16-column panel can use the flat FIFO transfer as well as either direct producer. Eligibility follows the target transfer contract and the 32-byte register-store addressing. The shapes used to fit the timing model impose no upper size limit on the producer rewrite.

### Repeated native producer ranking

The physical 950PR `unsplit-fifo-12-block-mid-slope-v2` archive compares
native FP32-to-BF16 RINT cast and FP16/BF16 broadcast multiply plus NZ repack
with the corresponding direct register writes. Within each of 12 matched
blocks, subtract each native route from the register route with the same
pitch, then average the two differences. Take the median across blocks and
divide by the row count. Fit the 16-epoch latency contrast and the 16-to-64
increment separately. The cast fit uses least squares with an intercept,
the number of full 64-column chunks and the presence of a tail. The multiply
fit uses the median at each measured width, pools both dtypes and interpolates
linearly in 32-byte panels. The uncertainty band uses the 75th percentile
of the normalized same-binary control bands in the archive.

The compiler applies this evidence to full unsplit FIFO sites with 16–128
rows, 16–144 columns and a statically known 16–64 epochs. It only orders an
equal-priced native and direct pair at the same pitch. The existing costs,
flat-route preference, and memory requirements still determine feasibility
and global selection. First use, symbolic trip counts, out-of-range geometry,
FP16 casts, explicit inserts and split FIFOs fall outside this fit.
The separate [64×144 FIFO comparison](#fp16-fifo-calibration) covers a subset of runtime bounds.
At intermediate multiply widths the probe labels the tie-breaker
`same-pitch-native-interpolated-width`. The 48×80 and 48×96 BF16 cases have
retrospective device comparisons. Width 112 and intermediate-width FP16
predictions remain provisional. All legal candidates stay available.
The measured contrasts include the fused helper, FIFO and Cube execution and
do not identify an absolute operator cycle count.

Run the replay from the same checkout and Python environment used for the
producer campaign. `ARCHIVE_DATA` is the extracted archive's `data` directory.
`EXTENSION_ARCHIVE` is the fresh 80/96-column archive with SHA-256
`b82f3ccf64bddeeb5cc35a18f0ec86dc338ebc168239442965b81cc34cfbc359`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python tests/benchmarks/a5_vec_to_mat/replay_native_rank.py "$ARCHIVE_DATA" \
    --extension-archive "$EXTENSION_ARCHIVE"
```

The replay refits while excluding all cases of each held-out shape, then
evaluates the final fit on the fresh widths. Its within-pitch report scores
both native/register pairs against the paired intervals and control band.
The full-route report starts with the padded native route and considers all
measured arms when counting resolved regret. That report isolates the effect
of changing the producer at the same pitch. Production can also select the
plain pitch or flat transfer and can reject an option under allocation pressure.
A producer input can also come from a dominating load into a private Vec
allocation. The input must still be dense and every use must be read-only.
The producer and its output handoff remain in the same block.

| Evaluation | At 16 epochs | At 64 epochs |
| --- | --- | --- |
| Held-shape, within pitch | 49 wins, 7 losses, 10 unresolved | 59 wins, 6 losses, 1 unresolved |
| Held-shape, switches to registers only | 12 wins, 0 losses, 4 unresolved | 21 wins, 0 losses, 1 unresolved |
| Held-shape, full route from padded native | 18 of 33 fastest, 3 resolved misses | 19 of 33 fastest, 7 resolved misses |
| Fresh widths, full route from padded native | 4 of 4 fastest, 0 resolved misses | 4 of 4 fastest, 0 resolved misses |

The fresh-width result is retrospective because those measurements were
available when selecting the model design. Separately, the ordinary compiler
replay across the original 44 cases at 16 and 64 epochs chose the observed
fastest route in 78 of 88 cells. Compared with padded native it improved 26
resolved cells and regressed in zero. Its one resolved miss against the
observed fastest was the 64×64 BF16 cast at 64 epochs. Its worst observed
selected-to-fastest ratio was 1.0872. All eight ordinary compiler selections
at the fresh widths were fastest in their archived comparisons. The replay
queried the solver with literal epoch counts and matched the selected route
labels against archived measurements of forced routes with runtime trip
counts. It did not time the newly compiled kernels on hardware.

### Runtime trip-count controls

These 64×144 FP16 unsplit FIFO kernels had unknown trip counts at compile
time. Each timed length used the same binary for a given route. The
unforced compiler selected RowPlusOne repack for both producers. These
measurements report device wall time for the complete mixed dispatch.

The multiply replay after the capability refactor ran on Ascend950PR
physical card 2. All four arms passed exact output comparisons. At 64
runtime trips, padded repack took 104.948 µs and padded direct took 86.198
µs. The selected/fastest ratio was 1.218. The paired gap was 18.750 µs
with a 95% interval of [18.341, 19.160] µs and a 0.342 µs identical-binary
noise band. The one-trip comparison was unresolved. At 15, 16 and 65
trips the resolved ratios were 1.069, 1.074 and 1.223. The paired gaps
were 4.402 [3.920, 4.883], 4.727 [4.328, 5.127], and 19.327
[18.977, 19.676] µs respectively. The comparison used two seeds with six
paired blocks each and 25 timed dispatches per arm per block after warmup.
The server archive is `build_output/accept-layout/p11/mul64x144/` with
the paired summaries in `p11/control*.txt`.

The add comparison ran on physical card 0 in TaskQueue job
`task_20261215_122411_2351516920` and passed exact output checks for all four
routes. At 64 runtime trips, plain and padded repack took 117.252 and 103.507 µs. Plain and
padded direct took 101.298 and 84.665 µs. The selected/fastest ratio was
1.223. The paired gap was 18.842 µs with a 95% interval of [18.455, 19.230]
µs and a 0.530 µs identical-binary band. See
`build_output/accept-layout/p21/add64x144/` for the binaries, hashes, board
report and timings. These complete-route results cover one geometry. They
supply neither a calibrated price for register add nor a distribution of
production trip counts. The compiler continues to use the same-pitch
estimates when the measured ranking does not apply.

A second add comparison compiled exactly 64 static epochs. On physical
card 0 in TaskQueue job `task_20261215_122646_23782125397`, the padded
repack took 103.694 µs and the padded direct route took 84.558 µs. The
ratio was 1.226, and the paired gap was 19.136 [18.607, 19.666] µs with a
0.760 µs identical-binary band. The direct route was faster at either
pitch in this fixture. See `build_output/accept-layout/p21s/add.txt`.
At that point the ordering was open because the pass can prove
the geometry and epoch count but cannot prove the same scheduling or
buffer reuse across callers.

### Sharing one NZ producer across handoffs

A native register recipe can serve multiple unsplit Mat handoffs when all
reads of its result occur in the producer's execution block, the endpoints
accept a common pitch, and no intervening effect invalidates the proof.
Each direct handoff requires the producer's actual NZ layout. A repack
requires a flat producer and can share one conversion with other readers
requesting the same NZ pitch. A flat reader, a descriptor edit through an
alias, a split transport, or a transfer in another execution block prevents
the shared direct rewrite. Forced routes that disagree on the producer's
physical layout fail before writeback.

The graph charges a direct producer once, including one analytical
same-pitch repack proxy for its implementation cost. The extra
RowPlusOne storage stays live from the producer until the last handoff.
Each reader still pays its own transfer. Comparable operation pricing
reports the two distinct producer configurations on the producer factor and
each handoff as a transfer component. Exclusive producer rankings do not
provide evidence for the shared case.

TaskQueue job `task_20261215_123651_2436731487` ran the 64×144 FP16
column multiply with two Mat readers and 64 runtime trips on Ascend950PR
physical card 0. All routes passed exact output checks. The compiler retained
the original plain repack at 122.893 µs. Padded repack, plain direct, and
padded direct took 109.521, 99.828, and 96.925 µs respectively. The
selected/fastest ratio was 1.268. The paired gap was 25.969 [25.669, 26.268]
µs with a 0.434 µs identical-binary band. The probe charged 142.113 estimated
cycles for each push and 216 estimated cycles for either direct producer
alternative. Each repack route paid 72 estimated native cycles and
144 estimated cycles for one shared conversion. The device
contrast covers one geometry and execution schedule. The next study tests a shared preference independently.

### FP16 FIFO calibration

**Decision, 2026-12-15.** For an unsplit A5 FIFO, break ties in favor of a direct
RowPlusOne writer for a 64×144 FP16 column multiply with one or two readers,
or column add with one reader. Require the full tile, all four alternatives
and one top-level sequential loop with a runtime bound or exactly 64 trips.
`PreferPaddedRegister` supplies the order. `OrderFifoProducer` marks it as
`padded-register` in the probe. Shared writers require agreement across
readers. The native instruction, conversion and per-reader transfer prices
stay unchanged. A dynamic bound carries no assumed distribution of trips.
A nested loop, branch, static one-trip loop, shared add or other width gets
no new preference. Existing fits still apply where supported.

**Fit.** Alternate two input tiles, load one scale row, compute the broadcast,
push the same representation to each reader and store each matmul result at
a distinct epoch offset. Time the entire mixed dispatch on 950PR. Compare
plain and padded repacks with plain and padded direct writes. In multiply,
add and two-reader multiply order, direct padded saved 4.25, 5.25 and 6.52 µs
over the original choices at 16 trips and 18.65, 18.86 and 25.58 µs at 64.
All six differences cleared the noise band. All three one-trip comparisons
were unresolved. At 16 trips the two shared direct pitches were unresolved
against each other (0.370 µs lower bound, 0.375 µs band). At 64 trips
padding saved 2.38 [1.93, 2.83] µs on that writer.

**Held-out comparison.** Freeze the order before measuring new seeds at 1,
32 and 65 runtime trips and a separate static 64-trip compilation. Old is
the forced route with identical AIC/AIV hashes to the Phase 1 selection.
It used padded repack for single readers, plain repack for two readers and
padded direct for static multiply. New is a separately compiled and timed
unforced dispatch. Fastest is the lowest mean of the four forced arms.
Padded direct had the lowest forced mean in every cell and matched both
child hashes of the new compiler. Sampling noise can give ratios below 1.

| Trips | Producer | Old µs | New µs | Old − new µs [95% CI] | Band ±µs | New / fastest | New − fastest µs [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| runtime 1 | mul | 57.33 | 57.18 | 0.15 [-0.24, 0.54] | 0.50 | 1.0010 | 0.06 [-0.29, 0.41] |
| runtime 1 | add | 58.75 | 58.54 | 0.21 [-0.07, 0.48] | 0.57 | 1.0021 | 0.12 [-0.29, 0.54] |
| runtime 1 | two-reader mul | 58.65 | 57.97 | 0.68 [0.20, 1.16] | 0.62 | 0.9999 | -0.01 [-0.48, 0.47] |
| runtime 32 | mul | 81.12 | 71.61 | 9.51 [9.02, 10.00] | 0.89 | 0.9981 | -0.13 [-0.66, 0.39] |
| runtime 32 | add | 81.13 | 71.49 | 9.64 [9.40, 9.87] | 0.48 | 0.9984 | -0.12 [-0.36, 0.13] |
| runtime 32 | two-reader mul | 90.77 | 78.31 | 12.46 [11.91, 13.02] | 0.37 | 0.9978 | -0.17 [-0.52, 0.18] |
| runtime 65 | mul | 106.12 | 86.76 | 19.36 [18.93, 19.79] | 0.49 | 1.0000 | 0.00 [-0.35, 0.35] |
| runtime 65 | add | 105.38 | 86.50 | 18.87 [18.46, 19.28] | 0.49 | 1.0018 | 0.16 [-0.16, 0.48] |
| runtime 65 | two-reader mul | 126.46 | 100.03 | 26.43 [25.97, 26.88] | 0.63 | 0.9982 | -0.18 [-0.64, 0.29] |
| static 64 | mul | 86.20 | 85.95 | 0.25 [-0.11, 0.61] | 0.48 | 0.9971 | -0.25 [-0.61, 0.11] |
| static 64 | add | 105.24 | 86.55 | 18.69 [18.17, 19.21] | 0.46 | 0.9995 | -0.04 [-0.52, 0.44] |
| static 64 | two-reader mul | 125.13 | 99.70 | 25.43 [24.83, 26.03] | 0.40 | 0.9990 | -0.10 [-0.58, 0.38] |

Each seed contributes three randomized arm orders and their reversals.
Use 10 warmups and 25 timed dispatches per arm, then take the mean of 12
block medians. Intervals use paired Student t differences with 11 degrees of
freedom. Resolve only when the interval clears the symmetric band set by
the largest absolute endpoint of the repeated padded-repack interval.
The plan initially named plain as the control. The harness repeated
`ROUTES[0]`, padded repack. All bands above use the actual identical pair.
One trip and unchanged static multiply remain unresolved. All other old
choices were slower. The results cover this fixture and schedule only.
No full-model, simulator or individual instruction timing was collected.

**Storage and replay.** All four alternatives remained feasible at 245,760
bytes. The direct padded writer adds nine 32-byte panel rows. The modeled
peak rose from 37,152 to 37,440 bytes on changed sites. At a synthetic
37,152-byte limit the probe fell back to padded repack for single readers
and plain repack for two. The emitted Vec address high-water marks at
normal capacity were 36,864 / 37,440 bytes for plain / padded repacks
and 37,152 / 37,440 for direct writes. Live bytes and allocated address
span can differ. The tight limit is a solver check only. For two readers
the default and DP solvers chose the direct writer. Greedy and greedy FM
retained the equal-cost plain repack. Both pushes remain in the emitted
code. The direct helper stores 128 columns and the final 16 into one tile.

The 64-input Phase 1 replay covered three pricing modes and four solvers.
Only dynamic 64×144 multiply changed written IR. Static 64×144 multiply
changed candidate order and diagnostics only. Seven PTO files and five
kernel C++ files matched on the independent controls, including two direct
padded writes in `wy_fast` and a padded split-gather repack in `chunk_o`.

**Reproduction.** PyPTO `69912240a` plus the archived Phase 1 and Phase 2
patches, runtime `9302b0346`, PTO-ISA `01439aa71`, PyPTO-Lib `77d40edbc`,
PTOAS 0.80, CANN 9.3.0-beta.1, Ascend950 ONBOARD, PYPTO planner. TaskQueue
assigned physical 950PR card 1, logical 0, software 25.9.0, firmware
9.2.0.103.201, compatibility `NOK`. Fit job `task_20261215_182928_4049856319`
saved all nine cells before the wrapper misread the appended device flag
as another trip count and exited 1. The corrected validation jobs
`task_20261215_183708_41992830681` and `task_20261215_183910_4296676140`
exited 0. All arms passed exact FP32 projection, unused-output sentinel
and wrong-count checks. The local `build_output/phase2-producer/` archive
contains `reproduce.txt`, patches, extension and child hashes, code,
board reports and timings. Run `tests/benchmarks/summary.py` there with
`work` set to the archive. Fit seeds were 17341 and 37663. Validation
seeds were 95071 and 108631. Use TaskQueue for every hardware replay.

### Direct NZ writes in production stages on 950PR

With the compiler and toolchain from the four-insert study above, compile
`pypto-lib` at `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f` in separate processes.
Use the Qwen3.8 GDN stages in `models/qwen3_8_27b` with 1024 tokens and the
32×128 MTP prefill fixture. Run Ascend950 ONBOARD with the PYPTO planner
through TaskQueue. Cards 4 and 6 reported Ascend950PR_957b, software
25.9.0, firmware 9.2.0.103.201 and `Compatibility NOK`. Recheck on a matched
stack before generalizing.

For each stage compare unforced AutoLayout with Default and forced site
choices. Check the push operands, identical Cube binaries and model references.
In each of six blocks per seed (7127, 20939), reverse the preceding random
order every second block. Check outputs before five warmups and after 15
timed dispatches. Average the 12 block medians of `device_wall_us`. Compare
paired differences with a two-sided 95% t interval (11 degrees of freedom).
Require the interval to clear a symmetric band whose radius is the larger
absolute interval endpoint of the binary-identical forced control. Intervals
are per comparison. Positive differences favor the compiler's selection.

| Stage | AutoLayout µs | Default µs | Forced alternative | Alternative minus AutoLayout µs [95% CI] | Band ±µs |
| --- | ---: | ---: | --- | ---: | ---: |
| wy_fast | 128.79 | 212.96 | Both padded repacks | 27.50 [24.67, 30.34] | 6.85 |
| wy_fast | 128.79 | 212.96 | Both plain direct writes | 37.60 [35.08, 40.12] | 6.85 |
| chunk_o | 270.82 | 284.78 | Plain repack | 12.77 [11.81, 13.72] | 1.03 |
| chunk_o | 270.82 | 284.78 | Padded direct write | 18.38 [17.41, 19.36] | 1.03 |
| chunk_h | 149.68 | 148.66 | Second site direct, both padded | 2.53 [−0.71, 5.76] | 3.66 |
| MTP | 100.18 | 100.38 | Padded direct write | 1.47 [−0.57, 3.52] | 5.50 |

Fresh seeds 9611 and 46141 reproduced both directions. At equal padded pitch,
direct writes saved 27.14 µs [24.97, 29.31] in `wy_fast` and cost 16.37 µs
[15.08, 17.66] in `chunk_o`. The control bands were ±4.32 and ±2.59 µs.
In `chunk_h` and MTP all comparisons remained unresolved. Retain the existing
rankings. A stage delta cannot price a register store. In particular the
split-gather preference only orders the two native repacks.

In `wy_fast` both FP16 column multiplies store directly with a stride of
129 blocks. Each 128×128 tile adds 256 bytes of padding and avoids a 32 KiB
read and write for repacking. Across 48 heads and eight chunks that removes
48 MiB of logical UB traffic. The same-pitch wins at 128 and 4096 tokens were
29.00 and 25.31 µs. Combining the two helpers to share the input read saved
another 12 MiB of logical reads at 1024 tokens but changed elapsed time by
−0.30 µs [−3.05, 2.46]. Interleaving two or four rows per iteration was also
unresolved at 128 and 1024 tokens. Both experiments kept allocation, FIFO
order and Cube code fixed. Neither warrants a lowering change.

### Producer contrasts on physical 950PR

The producer-only experiment on cards 7 and 4 used the same toolchain and
firmware as the production study above. The boards also reported
`Compatibility NOK`. Compile the forced direct and native pitch variants
separately. Use the emitted direct VF, the native PTO tile operation and
the corresponding NZ `TMOV`. Keep input and scale resident in UB. For each
pitch measure A (native operation), B (A plus repack), C (direct VF) and
an identical repeat of B. Exclude GM copies, FIFO waits and Cube execution.
Check the flat output or every logical lane of the panel-major packed output
against the CPU reference after each dispatch.

Read `get_sys_cnt()` around a loop with drained endpoints. Drop four
warmups and take the median of 11 samples. For each arm subtract the 16-trip
time from the 64-trip time and divide by 48. Use 12 paired blocks with
mirrored order and seeds 12011 and 6473. Repeat with 32 and 96 trips,
seeds 22409 and 3851 and UB bases shifted by 4096 bytes. The table reports
mean slopes in system counter ticks (1 ns on this stack). A negative C−B
favors direct NZ. All paired 95% intervals cleared the identical-B band.

| Producer | Pitch | A | B | C | C−B | Held-out C−B [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 column multiply 128×128 | 128 | 477.05 | 1112.82 | 666.15 | −446.67 | −446.65 [−447.28, −446.02] |
| FP16 column multiply 128×128 | 129 | 476.43 | 580.70 | 134.60 | −446.11 | −446.07 [−446.37, −445.77] |
| FP32 to FP16 cast 64×128 | 64 | 93.33 | 429.75 | 674.30 | 244.56 | 243.83 [243.37, 244.30] |
| FP32 to FP16 cast 64×128 | 65 | 93.35 | 164.28 | 531.00 | 366.72 | 366.46 [366.36, 366.55] |
| FP32 to BF16 cast 32×128 | 32 | 55.15 | 226.07 | 344.59 | 118.52 | 117.63 [117.49, 117.77] |
| FP32 to BF16 cast 32×128 | 33 | 55.16 | 97.58 | 278.82 | 181.24 | 181.21 [181.11, 181.31] |

Use dimensionless contrasts and one reference per geometry. Independent
per-pitch normalization would change the pitch preference even when the
two producer deltas agree. Require both pitches of both implementations,
private repacks, a proven native producer, and no force or price override.

- At 48 epochs on the unsplit FP16 multiply, divide C−B by the plain minus
  padded B gap. Both ratios round to −0.84. The single-use model is relative
  with a zero minimum. Charge the slower native pair 0.84 times its modeled
  pitch gap (377.07 cycles), leaving the direct pair at the common baseline.
  Keep the existing ordinal evidence at other supported loop counts.
- For the matched RINT/OFF split gather with 64×128 FP16 lanes, divide C−A
  by padded B−A. The producer core is charged upstream. Replace the direct
  proxy with 8.19 (plain) or 6.17 (padded) times the padded repack estimate.
  Keep the lane transfer separate. The second `chunk_h` helper independently
  reproduced C−B within 0.2% for both pitches.
- Keep the nested MTP BF16 cast on its fallback. The local contrast is
  reproducible, but its whole-stage comparison remains unresolved.

With fresh production seeds 8273 and 32573, the same-pitch saving for two
direct writes in `wy_fast` was 27.66 µs [25.68, 29.65]. In `chunk_o` the
padded direct cast cost 17.33 µs more [16.25, 18.42]. Both `chunk_h` and
MTP remained unresolved. The coefficients model local producer work.
They cannot predict the overlap with Cube work or a stage's wall time.

### How a handoff is priced

For current [prices and probe commands](auto-layout-operation-costs.md),
follow the selected producer, private or shared copy and each transfer.
To reproduce an earlier whole-route price experiment, use the revision
that produced its measurements. In particular the old per-site route
price override cannot express joint ownership when several readers use
one materialization. The current probe accepts individual component prices.

### Authored row-split FIFO

An authored AIV push can expose producer alternatives when both pipe initializers, the peer reservation and every matching AIC pop establish the same joined NZ Mat slot. Each Vec lane supplies half its rows. A full row/chunk register-store loop into a private flat view can write plain or RowPlusOne NZ directly. The compiler checks the loop coverage, both destination windows and the lifetime of the lane allocation. The separate native repacks remain available. All four routes participate in the ordinary solve. A separate repack pays for reading and writing the lane payload. An in-place change to the register store avoids that copy. Repeated-handoff hardware timings distinguish the two pitches, but their differences in nanoseconds do not establish absolute cycle costs for a single production handoff.

A full UP_DOWN `tile.aic_gather` can express the same two-lane transfer before the compiler creates the pipe. Separate repacks leave the source available to other readers. A compatible single-reader cast may instead write the selected layout into its own lane buffer. Both forms keep the two lane windows and the joined Mat slot. For a tuple-projected source, AutoLayout checks the backing tile before offering a repack. A sliced or strided backing keeps its ordinary transfer.

When ordinary gather lowering materializes an NZ adapter, AutoLayout accounts
for its allocation at the gather operation. The adapter is absent when the
producer already supplies the transfer layout. Explicit zero offsets and
canonical row strides in ordinary Vec-to-Mat handoffs are eligible under
the same geometry and backing checks as their implicit forms.

In the DeepSeek V4.1 drafter, two 32×512 BF16 lanes supply one 64×512 KV tile for QK and PV. Direct writes remove the decoder repack at both nonempty publication sites. The empty paths and the probability FIFO retain their own implementations.

[FP8 vector-to-Cube handoffs](a5-fp8-vec-to-cube-layout-design.md)
