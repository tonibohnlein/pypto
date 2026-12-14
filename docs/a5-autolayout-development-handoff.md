# A5 AutoLayout developer handoff

Take over development of `native-auto-layout-a5-calibration` on the machine with a physical Ascend950PR. This branch owns the A5 layout decisions, their implementation in the compiler, calibration on hardware, and regression coverage. The first device experiment below addresses one open model discrepancy. Continue from its outcome through compiler implementation, review and validation.

**Temporary branch note. Remove this file once the new owner has completed the transfer and recorded durable findings in the calibration docs, before merging upstream.**

## Checkout and branch map

```bash
git clone --branch native-auto-layout-a5-calibration https://github.com/tonibohnlein/pypto.git
cd pypto
git submodule update --init --recursive
git branch --show-current
git rev-parse HEAD
git -C runtime rev-parse HEAD
cat runtime/pto_isa.pin
```

Work on the named branch. The measured compiler baseline is `0e7619ae3c9d63e684e1503784b4425a46c8ec2e`; this handoff commit adds documentation on top. Use a task-local build of PyPTO, runtime `9302b0346dfc7fcbe209c5ec5f00b045b36cfb50`, PTO-ISA `01439aa71c1affc1751d60efa55324978bcfc533`, and PTOAS v0.80. Record the actual loaded extension, toolchain, SDK, firmware and physical device. Use Ascend950 ONBOARD and the PYPTO memory planner. The public checkout and installed A5 toolchain suffice for fresh experiments.

| Branch | Handoff baseline | Responsibility |
|---|---|---|
| **native-auto-layout-a5-calibration** | **0e7619ae3** | Continue here. A5 target capabilities, producer and handoff alternatives, physical-device ranking. |
| native-auto-layout | 38d07a430 | Base opt-in global AutoLayout pass, upstream PyPTO PR #3539. The A5 baseline adds 31 commits. |
| autotile-layout-costs | b5ca99d63 | Standalone A2/A3 L0 matmul schedule and output-store costing. |
| a5-autotile-layout-costs | 008c95125 | A5 L0 matmul schedule calibration. |
| joint-matmul-layout-tiling | a8ec0f5cc | Conditional matmul planning, joint layout/tiling prototype and forced schedule replay on an earlier A5 revision. |

A separate local experiment, `a5-autotile-k-split` at `50b57ffbb`, investigated a single-output K pipeline. It is outside this handoff.

## Where to work in the compiler

1. **Target and representation.** `src/backend/ascend/ascend_layout_spec.cpp` defines supported transfers and A5 ranking, including `VecToMatDeviceRanking::Ordinary`. Flat direct, a repack to plain NZ, and a repack to RowPlusOne NZ compete where the endpoint permits them. RowPlusOne adds one 32-byte Vector row per panel. Some exclusive register producers can write either NZ pitch directly. Explicit insert, unsplit FIFO, split FIFO and split gather have distinct execution contracts.
2. **Extraction and selection.** Under `src/ir/transforms/auto_layout/`, `extractor.cpp` creates compatible producer and consumer configurations. `nz_register_producer.cpp` describes supported producer rewrites. `operation_prices.cpp` freezes configuration prices, `model.cpp` accounts for conversions, `solver.cpp` selects and checks Vec capacity, and `writer.cpp` materializes the assignment. One produced representation can serve several consumers; charge each materialized copy once and account for its live allocation and each transfer.
3. **Meaning of a price.** A physical preference can break a tie among legal routes. A measured whole-route delta supplies no universal per-instruction price. The ordinary model includes measured finite-loop profiles. The separate PTO-ISA operation-price experiment requires a match to the emitted instruction, shape, dtype and lowering. In the archived production comparison it changed 53 component prices and zero executable choices. See [operation costs](en/dev/codegen/auto-layout-operation-costs.md) and [A5 route calibration](en/dev/codegen/a5-vec-to-mat-calibration.md).
4. **Debug and verify.** Build `auto_layout_solver`, `pypto_auto_layout_solver_test`, `pypto_auto_layout_pass_test` and `pypto_backend_extension_test`. Run the matching CTests and the focused Python suites in `tests/ut/ir/transforms/test_auto_layout_vector.py` and `test_expand_mixed_kernel_a5.py` when changing route selection or lowering. For a no-argument JIT specialization use `tests/benchmarks/export_auto_layout_input.py MODULE ENTRY OUTPUT --backend a5`. For a captured pre-pass IR file, the probe supports `list-vec-to-mat INPUT`, `force-vec-to-mat-sites INPUT OUTPUT OP_ID=ROUTE`, and `INPUT --backend a5 --dump-operation-costs`. Inspect the emitted caller and vector helpers; two legal solver configurations can emit identical device code.

## What the hardware established

- **Ordinary BF16 producer.** At 64×64 with four explicit consumers and 64 loop iterations, the backend profile favors padded NZ. A later physical fixture favored plain NZ. Both GM buffer reuse and the placement of return credits differed. Geometry, protocol, fanout and trip count alone gave the compiler one prediction for both fixtures. The next experiment isolates that discrepancy.
- **Register producer.** At 48×128 BF16 on unsplit FIFO, a generated register producer followed by a RowPlusOne repack was the fastest measured route at both 16 and 64 handoffs. A separate hand-written fixture also favored that route. Its direct arm issued a cast per 16-column panel, so its timings cannot isolate the cost of an emitted register store. Direct writes can win for other producers, including wide broadcast multiply.
- **Production anchors.** Qwen GDN `wy_fast` selects two direct padded register writes. In `chunk_o` a native padded split-gather repack beat plain by about 5% on physical A5; the corresponding `chunk_h` timing remained unresolved. For fresh compiles use `hw-native-sys/pypto-lib` at `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f`. In `models/qwen3_8_27b`, specialize `gdn_chunk_o_test` or `gdn_wy_fast_test` with `T_DYN=1024`. Compile in separate processes with `ir.OptimizationStrategy.AutoLayout`, `BackendType.Ascend950` and `ExecutionMode.ONBOARD`. These cases anchor other routes while the explicit-insert model changes.

## First investigation on the server

Test whether GM address reuse or slot-credit scheduling explains the ordinary-producer reversal. Budget one exclusive physical 950PR for up to two card-hours, with off-card preparation. This is a fresh controlled comparison. Recreate all four conditions from the checked-in fixture as described below. The previous device archives are optional.

### Build the paired fixture

In a task-local copy of `tests/benchmarks/a5_vec_to_mat/`, adapt the explicit Full-mode path in `kernel.cpp` (`vecToMat`, `cubeConsume`), `host.cpp`, and `oracle.py`. The checked-in CMake target links camodel. Build an onboard launcher against the installed ACL runtime, select the granted device and record elapsed device time around the mixed dispatch. Verify device linkage before booking. Add an epoch loop to **both** halves inside one dispatch; the existing host launch loop measures a different quantity.

For each epoch load one BF16 input tile and issue one shared TMOV into the chosen Vector representation. TINSERT into four separate NZ Mat slots. Use the same Cube operation, addresses within each tile, numerical data and ready signals in both pitch arms. RowPlusOne reserves one extra 32-byte row per 16-column panel. Cross the following settings:

| Factor | Setting 1 | Setting 2 |
|---|---|---|
| GM buffers | Alternate two input tiles and overwrite each destination's output across epochs | Read a distinct input and write distinct outputs for each epoch, using the same logical data sequence |
| Slot credits | After consuming all four slots, Cube returns one group credit before Vector reuses them | Cube returns one credit per consumed slot; Vector waits for that slot before reusing it |

Use balanced ready/return flags. Preserve the fence protecting reuse of the packed Vector buffer in every arm. Check the final epoch for unmatched waits. Size buffers for every addressed epoch and destination. Validate Cube outputs, physical packed bytes and guards against an independent oracle. Exercise a wrong-trip-count control with distinguishable inputs. For overwritten outputs, use a separate correctness run that observes the sequence. Save the source diff, pitches and code hashes and confirm that each pair differs only as required by the pitch.

### Measure and decide

1. Start with 64×64 BF16, four consumers. Compare plain and padded in the two diagonal conditions: reused buffers with group credits, then streamed buffers with per-slot credits. Measure total time for **16 and 64 epochs**; the primary contrast is plain minus padded at 64 epochs. A positive value favors RowPlusOne.
2. Use 12 paired blocks per condition, six per seed, with balanced AB/BA order and equal warmup. Interleave an identical-binary pair with the same fanout and loop length. Predeclare a symmetric noise band from that control. Resolve a winner when the paired 95% interval across blocks lies wholly outside the band. Report unresolved cells.
3. If the two endpoints reproduce opposing winners, measure the two crossed conditions with the same protocol. Freeze a predicted direction or tie before checking 48×64 BF16 at 64 epochs for both endpoint conditions. If the reversal does not reproduce, return the two measured intervals and the source, timing or synchronization differences that could explain it.
4. Compare the deciding condition with what the compiler sees in `src/ir/transforms/auto_layout/extractor.cpp`, the backend lookup in `src/backend/ascend/ascend_layout_spec.cpp`, and at least one compiler-emitted explicit handoff. Report a guarded preference only where the pass can recognize the condition. Where both regimes look identical to the pass, assess treating their ranking as unresolved while keeping both legal representations and their UB costs.

## Continue development after the experiment

If the fresh comparison validates a condition that the compiler can prove, carry the smallest necessary fact from extraction to the backend ranking query. If later scheduling or runtime reuse determines the winner and the pass cannot distinguish those cases, evaluate a tie for that domain. Keep legal candidates and UB accounting available to the solver in either case. If neither endpoint reproduces, investigate the emitted loop and timing sensitivity before adjusting the ranking.

Add a regression for the decision, its nearest unaffected control, and agreement between the selected and emitted route. Compare the unforced compiler with validated forced alternatives on fresh inputs. Report selected time divided by fastest measured time, the paired uncertainty, and changes to feasibility or resource use. Update the durable calibration documentation with the supported regime, have the change reviewed, and continue on the A5 development branch.

The next independent development question is whether a lowering-matched operation cost changes a real compiler choice. Use the solver probe with and without `--apply-comparable-operation-costs` to find differing assignments off-card. Freeze predictions and audit code before booking a device. Two known coverage gaps are the saturation-off MTP cast and the multirow FP16 column multiply in `wy_fast`. Keep local A5 route work separate from joint matmul tiling. Record compiler revisions, decisions, measurements and open questions in the server workspace so a subsequent developer can reproduce the reasoning.
