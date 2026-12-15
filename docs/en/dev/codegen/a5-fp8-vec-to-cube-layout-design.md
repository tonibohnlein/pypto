# A5 AutoLayout design for FP8 vector-to-Cube handoffs

## MX Right transpose on Ascend950

For an unsplit E4M3FN N×K right payload, the solver can choose **where the transpose happens**. It follows the SSA definitions of an INT8 bit view, scratch allocation, physical transpose over axes 0 and 1, reverse bit view and Right move feeding `tile.matmul_mx`. The input is a full, dense, row-major Vec tile. The four intermediate values and the Right result must each have one use. A shared intermediate, partial or sliced input, explicit pipe, split region or pending multistage pipeline excludes the new route.

| Solver probe route | Implementation | Additional peak UB for 128×128 |
| --- | --- | --- |
| `vec-transpose` | Transpose in Vec, pack K×N into NZ, transfer and load Right | 32 KiB |
| `mat-view` | Pack N×K into NZ, transfer, apply a Mat transpose view, load Right | 16 KiB |

Both choices retain the same logical K×N Right tile and E8M0 scale at `(k // 32, n)`. The second keeps the FP8 NZ repack and removes the Vector `TTRANS`. The model charges the pack, transfer and Right load in each route, plus the physical transpose where present. The transpose result overlaps first its workspace and then the NZ pack. The table excludes the common source. Whole-kernel allocation peaks depend on reuse elsewhere.

The backend declares this capability separately from native FP16/BF16 inserts and producer stores. A 32-byte panel spans 32 FP8 columns or 16 BF16 columns. The 16-column padding rules and measured rankings remain scoped to the validated routes. The backend requires complete 16×32 FP8 NZ boxes and a compatible transposed ZN descriptor. Matrix MX requires N divisible by 32 and K divisible by 64. The generated Right load has 8-bit step fields for N/16 and K/32. The consumer must use a full FP8E8M0 RightScale tile of shape (K/32)×N. Allocation feasibility is checked separately. The left operand decision below is unchanged.

### Independent work inside the pattern

The chain stays within one block. Independent loads and scale calculations can appear between its definitions. The writer leaves them in place, and removes the private chain only when the Mat view is selected. A source or alias write, a validity change, a barrier, an opaque effect or a crossed control-flow region keeps the physical route. A write to a distinct backing proceeds when the compiler proves it is independent. An unresolved alias keeps the physical route.

The capacity check uses the original positions for the physical route. Scratch is live from its definition through `TTRANS`, the transpose result from `TTRANS` through packing, and the packed copy at the Right move. The physical route can release a proven independent source after its last read at `TTRANS`. The Mat view route holds the source through packing. The lifetime of an unresolved or shared backing stays conservative.

On the standalone reordered DeepSeek 128×128 case, automatic selection and a forced physical route used the same instruction order in the source. Effective time fell from 1,791 to 1,061 µs, a **40.73%** reduction with a paired 95% interval of **[40.65%, 40.80%]**. Both matched the independent scores exactly over two seeds and six paired blocks per seed. The Ascend950PR reported compatibility `NOK`. In the earlier geometry check, the same-order N=32, 64 and 96 cases saved 34.22%, 58.86% and 43.71% respectively.

### Geometry replay

Use `tests/benchmarks/a5_vec_to_mat/mx_right.py` to compile the original pooled scorer for N=32, 64, 96 or 128 with `--pypto-lib CHECKOUT --n N`. Omit `--pypto-lib` and pass `--k 64` or `--k 256` for the independent MX fixture. Set `--solver` to the build's `auto_layout_solver` and give each compilation a separate output directory. Pass `--interleave-scale` to insert an independent RightScale move into the MX fixture. The driver saves the pass input and lowered IR. Use `--force vec-transpose` and `--force mat-view` to inspect both emitted routes.

### Physical validation

The original PyPTO-Lib DeepSeek V4.1 Flash `_prefill_index_scores` at `77d40edbc` compiled with AutoLayout, Ascend950 ONBOARD and the PYPTO memory planner. Both pooled cases ran 1,024 tokens with shuffled pages and groups. These times cover standalone planning, clearing, cache decoding and scoring. They exclude projection, selection and the rest of the model.

| Queries per tile | Forced Vec transpose (µs) | AutoLayout (µs) | Effective time reduction, paired 95% interval |
| --- | ---: | ---: | ---: |
| 4 | 1,788.164 | 1,059.242 | 40.76% [40.64%, 40.89%] |
| 1 | 5,742.210 | 2,805.691 | 51.14% [50.96%, 51.32%] |

For each case, all five unforced kernel binaries matched the forced Mat view and the hand-authored Mat view byte for byte. The forced Vec route reproduced the original binaries. Every FP32 score matched an independent CPU reference exactly, including masks and varying scales. Each of two seeds used all six orders of the two routes and an identical baseline control. Times are means of 12 block medians with 10 warmups and 100 timed dispatches per arm. Paired Fieller intervals cover repeatability on this board. The paired time savings exceeded the control bands of ±0.73 and ±2.59 µs respectively. These measurements validate the ranking only.

The build used PyPTO `c9d561216` plus the working tree changes, runtime `9302b0346`, PTO-ISA `01439aa71` and PTOAS 0.80. The Ascend950PR 957b reported software 25.9.0, firmware 9.2.0.103.201 and compatibility `NOK`. To audit an extracted site, use `auto_layout_solver list-vec-to-mat INPUT`, then `force-vec-to-mat-sites INPUT OUTPUT OP_ID=vec-transpose` or `OP_ID=mat-view`. The regression `TestMxRightTranspose` checks selection, writeback, capacity and exclusions.

## MX Left payload on Ascend950

**Decision.** Keep the existing payload repack for a full static, unsplit MX left operand. At the pinned versions it is the only one of the three proposed implementations that delivers the bytes the Cube instruction expects. The compiler change constrains the solver’s left operand to its inferred NZ representation. The public input program, generated transfer and scale representation stay the same.

**Scope and versions.** The compiler and PTOAS probes used `native-auto-layout-a5-calibration` at `2fe30e974` with the extractor change described below, PTOAS 0.79, PTO-ISA `45435c06`, the Ascend950 target and the PyPTO memory planner. The results cover a vector-side FP32 or BF16 activation quantized along K to E4M3 FP8, with an E8M0 scale per 32 values, and a Cube-side MX matmul in the same kernel. [Mixed-kernel fixture](https://github.com/tonibohnlein/pypto/blob/2fe30e974aa0663bc2554e05ddcc9bdb13aa7ebe/tests/st/runtime/ops/test_quantized_matmul_mx.py#L170-L190)

## Motivation and unit of optimization

The programmer chooses whether and how to quantize. AutoLayout can choose where the resulting payload takes on the layout required by its consumer. A separate repack reads one UB allocation and writes another. A producer that writes the required order, or a transfer that performs the permutation, could eliminate that work and shorten a buffer lifetime. The same question arises for any compatible vector producer feeding Cube. It does not require recognizing SwiGLU.

The unit of correctness is the pair consisting of the payload and its scales. A left payload element at logical coordinates `(m,k)` uses the scale at `(m,k // 32)`. The current implementation repacks the payload into plain NZ and packs the left scales separately in ZZ order. Changing the payload's physical address must preserve that association. The group-axis-1 path uses **MX_A_ZZ** for the left scales. The fixture's right scales use MX_B_NN. [Composite lowering](https://github.com/tonibohnlein/pypto/blob/2fe30e974aa0663bc2554e05ddcc9bdb13aa7ebe/src/ir/transforms/lower_composite/lower_composite_mx.cpp)

The pinned Cube instruction requires an NZ left operand and a physical K divisible by 64. [A5 MX operand checks](https://github.com/hw-native-sys/pto-isa/blob/45435c0624c1d0d056bf38aa60d4f56dc0ef3b6b/include/pto/npu/a5/TMatmul.hpp#L62-L71)

## Route decision

| Proposed route | Local result | Compiler treatment |
| -------------- | ------------ | ------------------ |
| Flat vector result → separate NZ repack → FIFO → Cube | The generated AIV issues one FP8 Vec-to-Vec `TMOV`, then pushes the NZ payload and the packed scales separately. The AIC pops both and executes `tmatmul.mx`. | Keep as the baseline. |
| Flat vector result → FIFO performs packing → Cube | PTOAS accepts a flat payload push. In the pinned A5 `TPipe`, an unsplit push calls `TINSERT_IMPL` at zero offset. For a full-width flat source, `TInsertNDImpl` copies one contiguous burst. It preserves the source byte sequence across all panels. | A one-panel identity is possible at the transfer level. Every legal full-tile MX case in this scope needs multiple panels and a permutation. |
| Quantizer writes NZ → FIFO → Cube | With the original source, scales, and workspaces, PTOAS rejects an NZ destination for `pto.tquant.mx` with “expects dst to use the row_major blayout”. The pinned group-axis-1 implementation uses contiguous or row-addressed payload stores. | Enabling this route requires a producer implementation capable of writing the NZ addresses and a corresponding compiler contract. |

The single-panel distinction follows from the address map. For a full compact FP8 tile with `R` rows aligned to 16, each 32-byte panel holds 32 columns. The flat offset is `r*K+c`. The NZ offset is `((c//32)*R+r)*32+c%32`. At K=32 the two addresses coincide everywhere. At K=64, element `(1,0)` moves from byte 64 to byte 32. Both the public quantizer and the MX matmul require physical K divisible by 64 for this full-tile case. Splitting a legal K=64 payload into two separate one-panel transfers would need a different producer, addressing and FIFO protocol. [A5 FIFO push](https://github.com/hw-native-sys/pto-isa/blob/45435c0624c1d0d056bf38aa60d4f56dc0ef3b6b/include/pto/npu/a5/TPush.hpp#L349-L372) · [A5 flat insert](https://github.com/hw-native-sys/pto-isa/blob/45435c0624c1d0d056bf38aa60d4f56dc0ef3b6b/include/pto/npu/a5/TInsert.hpp#L388-L415) · [Quantizer constraint](https://github.com/tonibohnlein/pypto/blob/2fe30e974aa0663bc2554e05ddcc9bdb13aa7ebe/src/ir/op/tile_ops/quant_mx.cpp#L191-L208) · [Matmul constraint](https://github.com/tonibohnlein/pypto/blob/2fe30e974aa0663bc2554e05ddcc9bdb13aa7ebe/src/ir/op/tile_ops/matmul_mx.cpp#L187-L202)

## Verification

All probes used M=N=64 and both input dtypes. The forced PTOAS probes changed the payload path in the real emitted mixed kernel. The source-layout check above concerns the device implementation. Numerical results below come from the PTO-ISA functional CPU simulator configured for A5.

| Physical K | FP8 panels | Public pipeline | Coordinates with distinct flat and NZ offsets | Baseline Cube outputs checked per input dtype |
| ---------: | ---------: | --------------- | --------------------------------------------: | --------------------------------------------: |
| 32 | 1 | Quantizer rejects K before handoff | 0 / 2,048 | — |
| 64 | 2 | Compiles through PTOAS | 4,032 / 4,096 | 4,096 exact |
| 256 | 8 | Compiles through PTOAS | 16,128 / 16,384 | 16,384 exact |

The right operand selected successive 64-column windows of the activation, allowing the checker to observe every K lane in the Cube result. All 40,960 output comparisons passed. In a separate instrumented replay, the checker captured the actual UB bytes immediately before each push. Both the FP8 panel order and the independently packed E8M0 scale bytes matched in all four builds. Flipping one payload byte or one scale byte in separate runs caused the corresponding byte check and the Cube result to fail. These checks establish the baseline on the functional simulator. Hardware timing remains unmeasured.

The functional simulator also returned 4,096 exact Cube outputs for a deliberately flat K=64 push. Its CPU FIFO copies logical tile elements between representations. The native A5 implementation takes the contiguous-burst path for this descriptor. Replaying that native byte copy with the same eight-value pattern puts the wrong payload code at 3,584 of 4,096 logical coordinates. This distinction matters when verifying future transfer routes. [PTO-ISA CPU FIFO](https://github.com/hw-native-sys/pto-isa/blob/45435c0624c1d0d056bf38aa60d4f56dc0ef3b6b/include/pto/cpu/TPush.hpp)

## Compiler changes and ownership

1. **Extraction and solver domain.** At the inferred-IR boundary the payload is a Vec → Left move. Mixed-kernel expansion introduces the Mat FIFO slot later. MX extraction already identifies the Left operand and records its consumer layout. For an E4M3 Left operand inferred as NZ, constrain the value's admissible layouts there. Existing configuration pruning removes the generic ZN producer alternative. This applies across producers feeding that operand. It preserves the distinct Right and scale roles and uses the existing solver. The native regression checks the actual producer configs, value domain and consumer requirement. At K=256 the public fixture now extracts 17 operations with 17 configurations, down from 18 configurations. [Extractor](../../../../src/ir/transforms/auto_layout/extractor.cpp) · [Native regression](../../../../tests/ut/cpp/auto_layout_pass_test.cpp)
2. **FIFO and ownership.** Milestone 1 covers `SplitMode::None`. All four compiled pairs use `split=0` for both payload and scale. A future direct route needs the same proof in extraction and mixed-kernel expansion. Trace projection 0 of the registered raw quantizer through its byte-preserving FP8 reinterpretation to a fresh, aligned, full-pitch allocation. Track projection 1 independently as exponents. Require any additional readers and mutable aliases to remain correct. A tuple projection alone does not establish ownership or pitch. Dual-AIV `SplitUpDown` would need aligned payload and scale split axes, per-half shapes and pitches, correct FIFO offsets and a matching reader before extending the selected-handoff gate. [Mixed-kernel expansion](https://github.com/tonibohnlein/pypto/blob/2fe30e974aa0663bc2554e05ddcc9bdb13aa7ebe/src/ir/transforms/expand_mixed_kernel_pass.cpp) · [FIFO codegen](https://github.com/tonibohnlein/pypto/blob/2fe30e974aa0663bc2554e05ddcc9bdb13aa7ebe/src/backend/common/pto_ops_crosscore.cpp)
3. **UB capacity.** The raw quantizer executes once. Its tuple consumes zero bytes as a container. The payload and exponent allocations start at the quantizer event, and composite lowering exposes the maximum and scaling workspaces as explicit Vec tiles. At FP32 K=256 the extractor reports 88,576 bytes live at that event: 65,536 input, 2,048 maximum workspace, 4,096 scaling workspace, 16,384 payload and 512 exponents. The scale pack has its own explicit workspace later. These are quantizer-event bytes. Comparing future routes also requires measuring the later coexistence of the flat source and packed destination through the FIFO write, including other readers, loops and alias lifetimes.
4. **Writeback and cost ownership for a future second route.** Add a solver configuration only after both endpoints implement it. Carry that selection into expansion, then check the emitted AIV and AIC jointly. Charge the changed producer store, each repack per creation, and each transfer per use. An instruction that combines packing and transfer incurs one charge. Keep identical quantization arithmetic and scale packing common to both arms. Constrain overlapping UB allocations separately. The current generic move estimate does not measure the FP8 FIFO route. One legal implementation gives no relative cost to fit.

## Acceptance for a new backend route

A new primitive could reopen the comparison. First compile and verify it on the same full-tile fixtures with the independent payload, scale and Cube checks. Extend to a second row-major reader and tight UB to exercise placement and feasibility. RowPlusOne, right-operand quantization, partial tiles and GM staging each require their own representation and legality evidence.

With two executable routes, measure three regimes on A5 silicon. Measure the first handoff, the incremental slope of repeated handoffs in one dispatch, and a real pipelined K-loop where the vector side quantizes the next panel while Cube accumulates the previous panel. Keep useful arithmetic, iteration count, scales, credits and output fixed across routes. Check emitted waits and issue order so the loop actually overlaps work. Use paired randomized order, a same-binary control and held-out tile shapes. Enable automatic ranking only where the measured order resolves and the selected route fits UB. FP16/BF16 padding measurements supply neither this FP8 ranking nor its coefficients.
