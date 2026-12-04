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
| One panel, 16–64 rows | 0 | 18.17 + 1.072 × rows | 18.17 + 1.072 × rows |
| 32, 64 or 128 columns | Ineligible | 0.501 × rows × (columns/16 − 1) | 0 |

Rows are multiples of 16, up to 128, and tiles contain at most 8,192 elements. Normal target legality and Vec allocation checks still apply. The measured width effect is a route-level contrast. It does not identify which instruction or bank contributed the cycles.

The resumed 950PR campaign at `d1928ba5` (archive SHA-256 `5a77e2c4ce8e348b8d5621c9aefa9cf09e42539c9cddf2fefeba62f319a9dedf`) supplies the fit. In `scores/training-rankings.json`, select fanout one and pool both protocols and dtypes. Fit plain minus direct against an intercept and row count on six one-panel groups. At greater widths, fit plain minus padded through the origin against rows × (panels − 1) on four groups. The one-panel table treats both packed routes alike. Sixteen single-consumer groups from the archived holdout agree on the fastest route. The form of this fit was chosen after the rankings were known.

Shared handoffs use separate component prices when supplied, otherwise the backend retains its established lowering. The component calibration fits repacks against an intercept, vector iterations (rows × ceil(columns/128)) and active 32-byte blocks (rows × columns/16). Its padded insert contrast uses the number of source gaps (columns/16 − 1). Single-consumer timings do not establish those component coefficients.

### Writing NZ in the vector producer

AutoLayout can consider an outlined BF16 producer that writes plain NZ
directly. The compiler requires a private, fully valid tile, one call site
and one following Mat handoff. Each recognized register store starts on a
16-column boundary and stays within one logical row. The producer writes to
the original UB allocation. A separate repack requires a second allocation
and a conversion after the producer runs.

The solver compares a direct producer's block-strided store and plain-NZ
insert costs with the contiguous store, repack and insert costs of the
ordinary alternatives. Store prices match the register lane count and the
32-byte block stride. The existing relative calibration starts from
materialized row-major bytes, so the backend needs additional component
measurements before it can score the direct producer. The compiler probe
accepts `register-nz` to inspect this route without using a timing estimate.
If the ordinary plan exceeds Vec capacity at the repack, the solver can
select the proven direct producer to fit the allocation. Its unknown cycle
cost does not participate in route ranking.

For a camodel comparison, start with the same BF16 register-cast program
before AutoLayout. Run `auto_layout_solver force-vec-to-mat` with
`register-nz`, `plain`, and `row-plus-one`, then run the production suffix
and PTOAS for each arm. Compare completed task cycles in both protocols
with the same input, cast, Mat destination and Cube reader. Verify the full
Mat payload and Cube output before using cycles. This comparison ranks the
complete routes. Separate matched controls are required to fit store,
repack and insert costs.

[FP8 vector-to-Cube handoffs](a5-fp8-vec-to-cube-layout-design.md)
