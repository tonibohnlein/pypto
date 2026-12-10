# A5 Vec-to-Mat camodel calibration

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
| BF16 64×64 | Both | 1 or 4 | padded / padded / padded |
| FP16 64×64 | FIFO | 1 or 4 | padded / padded / padded |

The physical model uses the paired full-route samples from the December 5 archives `40cb83d256e18eb614b38b09a33fdf9eb167558a77db38461f1825c2dc5a9c62` and `704e0ca1c6f6c64faa9192ebf4b13872805aa0ab14980c9965ac270f891e96c8`. For each length (1, 16 and 64), take the median per arm within each accepted block, then average the eight paired plain-minus-padded differences in ns. The uncertainty is the paired 95% t half-width plus the absolute mean and 95% half-width of the same-binary control. Values are rounded to 0.1 ns.

For a known loop length, start with the first-handoff difference and accumulate the average incremental difference over epochs 2–16 and 17–64. Longer loops extrapolate the last segment with growing uncertainty. Unknown lengths give a tie. For off-grid fanout or geometry, use the most specific profiles for the same dtype and protocol, prioritizing exact geometry, then exact fanout. Require their directions to agree outside uncertainty before preferring a layout. A single read at one epoch with no matching physical profile uses the single-use geometry estimate. An unresolved comparison exposes both legal repacks, prefers plain on a tie and still allows the capacity solver to choose. These predictions outside the measured points have no independent timing validation.

For a straight-line, fully active FP32-to-BF16 register cast followed by a reshape and one mixed-FIFO handoff, the 950PR measurements cover 16, 32, 48 and 64 rows at widths 64 and 128, plus 32×192. Each shape was tested at 1, 16 and 64 epochs. The frozen physical-device fit estimates the time saved by padded repacking over plain repacking in ns as `(epochs - 1) * stores * (0.84525 + 0.14425 * panels)`, with 64 lanes per store and 16 columns per panel. The training same-object band is `328.845 + (epochs - 1) * 7.768` ns. First use ties. The extended sweep at 64×64, 64×128 and 32×192 confirmed the padded route at 16 and 64 epochs. At 32×192 and 64 epochs the fit predicted a 15.58 µs saving across the sequence and the device measured 11.94 µs. The solver uses the direction of the difference. Other aligned shapes and known positive trip counts use the same fit as an extrapolation. For a symbolic trip count, all four proven routes remain available in stable tie order.

For an exclusive, fully overwritten destination the compiler also offers plain and RowPlusOne NZ register writes. It ranks all four implementations with the frozen physical-device contrasts from `inputs/refit.json` in archive `dc6667dbde9ae914ea76674c5a75ba0c2c1fa72b3579faad92046c11ffd781a4`. Routes within the same-object band of the fastest available estimate use the stable order plain repack, padded repack, direct plain, direct padded. A direct write uses one UB allocation from the producer through the handoff. Its block stride is the row count for plain NZ and the row count plus one for RowPlusOne. The latter reserves an additional 32 bytes per panel.

The device model orders equivalent legal repack configurations, with plain first on a tie. For a shared handoff group, the solver selects one common repack before checking UB capacity. Capacity repair can switch the whole group to plain NZ if the padded copy does not fit. Both retain their allocation requirements. These local contrasts add no absolute cycles to the global objective. FP8, unmeasured fanouts and dynamic trip counts have no device price from this campaign.

### Proving an existing FIFO source

An unsplit one-panel A5 push may use the existing flat Vec allocation when the live descriptor spans the whole tile, the backing has dense aligned rows, and every lane has been initialized. The analysis follows bare aliases and descriptor updates separately from storage writes. A fresh fillpad covers its destination when the source's current data window is initialized and the fill establishes the fringe. Widening a descriptor by itself leaves the initialization footprint unchanged. Unknown views and slot geometry can exclude direct reads while the ordinary backend transfer remains available.

Extraction, mixed expansion, and PTO emission verify the current IR. The analysis tracks descriptor validity and initialized storage separately. A write through a flattened alias invalidates the same backing. Straight-line code uses a hash table. Branches share unchanged storage states and retain the initialized rectangle and descriptor information common to both exits. Loop analysis visits the body once and accounts for aliases carried across iterations. For an explicit BF16 NZ insert, a symbolic destination row can reach lowering. The offset-specific calibration table requires known coordinates.

Register pricing uses the same alternatives with and without calibration. When a device comparison supplies only an ordering, the compared routes share the analytical transfer plus plain repack estimate. Device order resolves the tie. The score is in estimated cycles, and the ranking retains its ordinal provenance.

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
FP16 casts, explicit inserts and split FIFOs use the ordinary estimates.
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

### Per-site compiler probe

Use the `auto_layout_solver` executable with a serialized program captured
just before AutoLayout. `list-vec-to-mat INPUT` reports operation IDs,
available routes, pitch, ordinary selection and pricing provenance. To force
multiple sites, run `force-vec-to-mat-sites INPUT OUTPUT OP_ID=ROUTE [...]`.
Only the specified sites are constrained. The benchmark can also inject
`price-vec-to-mat-sites INPUT OUTPUT OP_ID=ROUTE=CYCLES [...]` while retaining
all alternatives and running the ordinary solver on that instance. Run the
production suffix on `OUTPUT` to inspect or compile the resulting FIFO.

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
