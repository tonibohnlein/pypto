# Gate 4 writeback qualification

This is a host compiler audit, not a device correctness or performance claim. A
native capability predicate, Tile IR emission, PTOAS assembly, and Buffer
ownership are separate gates. Rows below name the concrete tested forms, not all
combinations accepted by an ISA. Buffer admission is conditional on the entire
function and its execution contract. Ownership observations apply to the specific qualified examples below; other
shapes, options and targets require separate qualification.

| Target; operation; dtype; destination layout | Tile / native evidence | PTOAS v0.80 evidence | Buffer owner or first refusal |
|---|---|---|---|
| A2/A3; ordinary Acc → GM; FP32 → FP32; ND | Full and 96×528 tiled stores, including 16-column tail, retain placed source shapes and destination byte coverage. | Both grids preserve the same placed payload with AutoSync enabled and disabled; PTOAS assembles the owned outputs. | Selected Buffer owns the tested grid; conservative-prefix AutoSync owns it when enabled. |
| A2/A3; ordinary Acc → GM; FP32 → FP32; NZ C0=8 | Same placed grids and byte coverage after NZ blocking. | Both grids assemble. | Both 32×64 and 96×528 are now Buffer-selected and PyPTO-owned. The split grid has store widths of 256, 256 and 16; the independent coverage test visits every output element once. |
| A2/A3; Acc → GM; INT32 → FP16; NC1HWC0, literal scale 0.5 | 32×32 product written into a 1×2×2×16×16 offset window. | Assembled by PTOAS v0.80 with PyPTO synchronization ownership. | Buffer selected; replay checks the matmul payload and untouched spatial gaps. |
| A2/A3; ordinary Acc → GM; FP32 → FP32/FP16/BF16 and INT32 → INT32; NC1HWC0 | Four unscaled dtype examples use blocked windows. | All four assemble with PyPTO ownership (`blocked-dtypes.log`). | Buffer selected in the four examples. Other modes and targets are unmeasured. |
| A2/A3; ordinary Acc → GM; FP32 → FP32 or INT32 → INT32; NZ C0=16 | DSL emits blocked 5-D NZ partition descriptors. | Both A2 examples fail `make_tensor_view`: expected `shape[4]==8`, got 16. | Not assembler-qualified; do not infer support from Tile emission. |
| A2/A3 and A5; Acc → GM; INT32 → FP16; ND scalar literal, runtime FP32 or packed 64-bit control | FIXPIPE tests check emitted scalar packing and operands. The target predicate also permits other dtype pairs; it is not an assembly test. | Emission tests alone do not establish assembly for every control or target. | Baseline selector refuses scaled transfer options/operand recipe; Tile planner retains it. |
| A2/A3 and A5; Acc → GM; INT32 → FP16; ND per-column Scaling buffer | Tile emits an `fp` operand; A2/A3 and A5 phased forms retain partial/final attributes in IR. | A5 default-phase vector FIXPIPE fixture assembles. A5 final-phase `fp` store fails: `expects fp form to use the default stPhase`. | Baseline selection refuses scale transfer; Tile planner retains it. A scale is a local read, not a scalar-only control. |
| A2/A3; Acc → GM; FP32 → FP32; ND atomic add | Store mode predicate qualifies this particular atomic pair; destination has read/write semantics. | Check the actual emitted form separately for each target and dtype. | Qualified A2/A3 Buffer atomic store uses FIX; unsupported atomic combinations are refused. |
| A2/A3 and A5; batched Acc → GM; INT32 → FP16; ND scale | Flattening test preserves the scale operand on every page. | This is a transform test, not an assembly or Buffer ownership test. | Baseline scaled transfer refusal applies; no batched ownership claim. |
| A2/A3 and A5; Acc → Mat; INT32 → FP16; scalar or Scaling buffer | Tile tests cover move, insert and extract and operand placement. | A5 default-phase vector fixture assembles TMOV, TINSERT and TEXTRACT with Scaling. | Baseline scaled Mat insertion/move requires a Buffer recipe and is refused. Unscaled A2/A3 FP32 → BF16 ReLU insertion has its own geometry-qualified Buffer recipe. |
| A5; Acc → Vec; INT32 → FP16; scalar or Scaling buffer, ND mailbox | Direct peer tests cover whole, source-window and destination-window forms, runtime and packed controls. | Tested direct forms assemble, including selected-lane modes; this does not qualify all phase/scale combinations. | Direct peer transport has its own Buffer admission constraints; these tests alone do not prove Buffer ownership. |

The nine positive A2/A3 assembly and ownership examples above cover two ND grids, two NZ grids, one scalar-scaled NC1HWC0 store and four ordinary NC1HWC0 dtype pairs. Three assembler controls reproduced a restriction: two A2 NZ C0=16 dtype cases and one A5 non-default FBUF store phase. Five other writeback rows still require Buffer qualification for their scaled or phased forms: ND scale controls, per-column Scaling, batched scaled stores, scaled Mat writeback and A5 Acc-to-Vec. Ordinary FP32 ND atomic add uses its existing contract. The five quantization rows have separate dispositions in the [quantization matrix](60-gate4-quant-qualification.md).

FIXPIPE reads the valid Acc window with its physical source pitch and writes the
selected destination window. Atomic add additionally reads the old destination;
a partial write must preserve bytes outside the window. The default empty store
may disappear, whereas a final-phase empty store retains its synchronization
meaning and the tested statically empty final form is rejected by PTOAS. These
are distinct from a reservation: the baseline `buffer.store` sync contract
assigns Acc stores to FIX and records operand effects, but does not declare a
writeback-specific implicit workspace reservation. Do not assume that a future
scale or target variant has no implicit effects without its native contract.

The native dtype predicate is [`AscendFixpipeSpec::SupportsFixpipePreQuant`](../../../../src/backend/ascend/ascend_fixpipe_spec.cpp),
including destination and packed-control distinctions; GM pairs come from
[`SupportsAscendGmPreQuant`](../../../../src/backend/ascend/pto_ops_memory.cpp).
The admission and effect checks are in
[`select_buffer_ir_functions_pass.cpp`](../../../../src/ir/transforms/select_buffer_ir_functions_pass.cpp) and
[`buffer_sync_contract.cpp`](../../../../src/backend/common/buffer_sync_contract.cpp).
MX is covered by separate Gate 4 qualification work and is not implied by this table.

Host evidence: [`test_direct_fixpipe_writeback.py`](../../../../tests/ut/codegen/test_direct_fixpipe_writeback.py),
`TestFixpipeEpilogueCodegen` and `TestTileStoreAttrsCodegen` in
[`test_pto_codegen_ops.py`](../../../../tests/ut/codegen/test_pto_codegen_ops.py),
[`test_block_nz_tensor_views.py`](../../../../tests/ut/ir/transforms/test_block_nz_tensor_views.py),
and the batch operand test in [`test_flatten_tile_nd_to_2d.py`](../../../../tests/ut/ir/transforms/test_flatten_tile_nd_to_2d.py).
The first host run had 225 passes and one failure in the unrelated peer-initialization
A5 VF object compilation because the CANN toolchain was not initialized
(`ASCEND_HOME_PATH` and `bisheng` were unavailable). Reproduction inputs and diagnostics for the three
assembler refusals are in `build/plan60-gates234/matrix/` in the qualification
workspace; they are generated artifacts, not portable source fixtures. A further
37 store, atomic, batching and grid cases passed; the debug-codegen suite passed
200 cases, including the two blocked replay tests. These counts do not measure
untested dtype, target, phase or scale combinations.
