# AutoLayout operation costs

AutoLayout selects compatible layouts and implementations for a program before
PTO code generation. It minimizes modeled operator and conversion cycles
subject to the target's storage, operand, and lowering constraints. The
[AutoLayout strategies](../passes/00-pass_manager.md#autolayout-strategies)
describe how to opt in, offer named read-only inputs, and prepare inputs for
dispatch.

## Legal configurations and the objective

Extraction builds a catalog of producer layouts and operator configurations.
Each configuration specifies its input slots, output layout, and estimated
execution cost. The target's layout capabilities, actual tile geometry, valid
regions, and lowering determine which configurations can enter the catalog.
The solver chooses from that catalog. Writeback then materializes the selection
and checks that it can be lowered.

The objective sums the cost of each selected configuration over its invocation
count and the costs of materialized conversions at their respective execution
counts. A metadata view contributes no copy cost when both layouts describe
the same bytes. A named ND input selected for NZ may have a loader packing
cost. With a finite `expected_uses` and a reusable input, the model charges
that pack once across the horizon. In `steady_state` it scores an invocation
after reusable inputs have been packed. Preparing inputs and holding their
physical storage still have runtime costs. A dense input spanning just one C0
can be blocked as a view when ND and NZ have identical byte order.

The cost model uses the bound target's layout, L0, and memory specifications.
For example, Ascend910 and Ascend950 have different NZ load encodings. The
same estimator first resolves a legal transfer, then applies the target's
rates. A cost estimate ranks implementations within the legal set.

## Analytical estimates

| Work | Estimate |
| ---- | -------- |
| Ordinary Vec arithmetic | Elements divided by Vec throughput. Dense column expansion also has issue terms per row and per register chunk where the backend specifies them. |
| Cube MAD | Target issue overhead plus the number of M, N, and K fractals, scaled by the dtype's passes and target throughput. M and N use 16-element blocks. K uses the target's fractal byte width divided by the operand byte width. |
| ND load into Mat | Payload bytes divided by contiguous or strided bandwidth. The per-row, per-C0 addressing term is currently zero on both targets. Short strided rows pay a penalty based on the gap to the target's access granularity. |
| NZ load into Mat | Batch count times valid rows times column blocks times 32 bytes, divided by NZ bandwidth. The window must fit the target's addressing encoding. The model has a per-extra-burst issue term, currently zero on both targets. |
| Materialized GM input pack | Fixed setup plus payload bytes divided by the packing rate. |
| Vec transpose | Fixed setup plus one read and one write of the payload at the on-chip relayout rate. A companion view can reuse those bytes. |
| A5 flat-to-NZ Vec repack | Fixed setup plus row work. For each row, the model charges a read and write of each 256-byte chunk, including a masked final chunk. Plain NZ also pays an addressing term proportional to the nonnegative difference between 32-byte panels and chunks. |
| Vec-to-Mat transfer and subsequent move | Each reader pays for its payload transfer and any subsequent Mat-to-operand move, using the applicable rates and layout costs. |

Repeated Mat loads can receive a modeled L2 reread discount on traffic beyond
the source footprint. Extra issue cycles still apply on every invocation. The
cost estimates describe the compiler's objective. Elapsed time also depends
on overlap, synchronization, memory behavior, dispatch, and setup.

## A5 handoffs and shared storage

The same physical operand contract covers explicit AIV insertion, mixed
FIFO transfers, and supported split FIFO transfers. For compatible FP16 or
BF16 tiles, an aligned flat insert can use the native transfer when the source
and Mat destination each span one 32-byte panel. Wider flat inputs use a pack
where the backend and valid window permit it. A split FIFO also needs proof
that both lanes use compatible slots and the producer initialized the bytes
that will be read. A 64-column write into a 128-column slot fails that proof.

A handoff identifies its actual source operand and its required input layout.
A required producer layout can constrain the source before conversion. A
private adapter changes the execution layout at the reader. For instance,
a reader can use a shared transpose to obtain a flat tile and pack that tile
into a private allocation for its transfer.

| Implementation | Where cost and storage belong |
| -------------- | ----------------------------- |
| Authored NZ operand or supported flat insert | The reader pays the transfer. The source already satisfies the operand contract. |
| Shared NZ repack | One copy per value and pitch where it can dominate all compatible readers without crossing a write or execution boundary. All readers pay their transfers. |
| Private NZ repack | One copy and its temporary storage at each reading invocation that needs it. An outlined VF still pays for writing its original source. |
| Direct outlined VF write | The coupled configuration prices the VF stores at the chosen NZ pitch and the reader transfer. |
| Direct native producer write | The producer implementation is priced once. The compiler intersects the pitches supported by its readers and each reader pays its own transfer. |

An ordinary repack can use a fully initialized source even when no direct
register recipe is available. Direct writers also require a supported producer
recipe, compatible uses, and proof of ownership and lifetime. Authored
static pipeline flags in the AIV function require the author to pack the
source before signaling MTE3. Cube-only flags leave Vec synchronization
available to the assembler.
With manual buffer tokens, a synthesized repack requires EVENT synchronization
and any per-kernel BUFID override must be disabled. A caller using BUFID with
manual tokens can provide and synchronize its own NZ source.
The [backend layout repair pass](../passes/24-resolve_backend_op_layouts.md)
describes the ordinary explicit AIV path.

As a simple cost example, consider a producer priced at 32 cycles, a pack at
48, and two transfers at 32 each. A shared pack totals 144 cycles. Two private
packs total 192. A direct producer implementation at 50 cycles totals 114.
Every alternative includes both transfers.

### Vec capacity

Plain NZ stores the logical payload. RowPlusOne reserves an extra 32 bytes
per 32-byte-wide panel over the life of the allocation. A 64×64 BF16 tile
uses 8,192 bytes in plain NZ and 8,320 bytes in RowPlusOne. The extra row changes
addresses and capacity while the transfer carries the same payload.

The live UB estimate includes overlapping source and destination buffers,
workspace, and mandatory pipe storage where applicable. In the shared
64×144 FP16 native producer regression, the modeled peak is 37,152 bytes
for plain NZ and 37,440 for RowPlusOne. Reducing the RowPlusOne limit to
37,439 triggers layout capacity repair. Lowering the limit for the plain
case to 37,151 puts its existing allocation footprint over budget. The
layout conversion capacity check handles added layout storage. The normal
memory planner must still accept the complete baseline allocation.

## A5 MX Right transpose

The Ascend950 view route covers an unsplit, full, dense row-major
`FP8E4M3FN` Vec tile of shape N×K with the authored `INT8` bit-view chain.
Extraction follows the carrier view, scratch allocation, physical transpose,
reverse view, and Right move into `tile.matmul_mx`. The private intermediates
must each have one use. The surviving Right value may feed multiple products
when every use is a compatible MX right operand. An explicit target-only Mat
move is eligible when it immediately precedes the Right move in the same block
and its result is private. The view route packs at that Mat site and loads at
the original Right site. A layout pin on either Mat axis, a write to the source
or an alias, a change to validity, or an opaque effect that prevents moving
the pack preserves the physical route.

The target checks complete 16×32 FP8 NZ boxes and a compatible transposed ZN
view. N must be divisible by 32 and K by 64. The Right load's step fields
must be able to encode N/16 and K/32. Each product's paired `FP8E8M0`
RightScale tile must have a full (K/32)×N valid region and the expected MX scale
layout. The products retain their scale operands and share the cost of one pack,
transfer, and Right load.

| Route | Execution | Additional modeled peak UB for a 128×128 payload |
| ----- | --------- | -----------------------------------------------: |
| `vec-transpose` | Transpose in Vec, pack K×N as NZ, transfer, and load Right. | 32 KiB |
| `mat-view` | Pack N×K as NZ, transfer, view the Mat allocation as transposed ZN, and load Right. | 16 KiB |

The example excludes the shared source. Both routes pay for packing, transfer,
and Right load. Only the physical route pays for Vec transpose and its
overlapping workspace. The view preserves the logical Right operand and
scale indexing. `FP8E5M2` continues through the physical transpose. This
choice applies to the right payload. The inferred MX left payload and packed
FP4 operands retain their existing representations.

## Probe and verification

Build the native probe in an existing CMake build with testing enabled.
Its input is a serialized `Program` captured after
[InferTileMemorySpace](../passes/22-infer_tile_memory_space.md) and before
AutoLayout. Use the backend that produced the capture. The A5 handoff
subcommands always use Ascend950.

For a JIT entry with a no-argument specialization, the exporter saves the
actual input to the pass. The following commands use Ascend950.

```bash
cmake --build build --target auto_layout_solver
python tests/benchmarks/export_auto_layout_input.py model.py entry before.msgpack --backend a5
probe=build/tests/ut/cpp/auto_layout_solver
"$probe" before.msgpack --backend a5 --dump-costs
"$probe" before.msgpack --backend a5 --dump-parity > parity.tsv
"$probe" before.msgpack --backend a5 --dump-parity --solver-mode dp --time-parity
"$probe" list-vec-to-mat before.msgpack
"$probe" explain-vec-to-mat before.msgpack --write-priced-ir after.msgpack
"$probe" explain-vec-pipe before.msgpack --vec-capacity-bytes 37439
```

`--dump-parity` reports candidate layouts, prices, selected configurations,
conversions, and Vec peaks. It also accepts `--vec-capacity-bytes`.
`--time-parity` measures solver time on the host. Use a separate output file
for each revision. Keep the input, backend, solver mode, and capacity identical
and compare the candidate catalog and selections as well as objective totals.
Check candidate legality independently of modeled ranking. After writeback,
run the remaining pipeline passes to generate the program's final artifacts.

Use a site ID from `list-vec-to-mat` to force an available route, such as
`mat-view` for an eligible MX Right handoff. For a native FIFO with factored
costs, the pricing probe can override a component such as `pack:plain`.
Its producer and pack overrides apply consistently to all readers of the same
source. To force by protocol, use `force-vec-to-mat INPUT OUTPUT PROTOCOL ROUTE`
with `aiv-insert` or `mixed-fifo`. Forcing and repricing affect only that probe
invocation.

```bash
"$probe" force-vec-to-mat-sites before.msgpack forced.msgpack "${mx_site}=mat-view"
"$probe" price-vec-to-mat-sites before.msgpack priced.msgpack "${fifo_site}=pack:plain=48"
```

The port reproduced the pinned donor's 232 captured layout graphs, including
candidate prices and solver decisions. The supplemental split FIFO checks
cover the deliberate rejection of the 64-of-128-column initialization.

The native CTest targets `pypto_auto_layout_solver_test`,
`pypto_auto_layout_pass_test`, and `pypto_auto_layout_a5_test` cover the
solver, extraction and writeback, and A5 rules. For emitted routes, compare
generated PTO and assembled caller and helper code on the same specialization.
Check data and scales against an independent numerical reference on hardware.
Use matched builds and inputs, keep setup and steady-state measurements
identifiable, and compare timings on the same device. The original conditions,
cases and measurement chronology are at the
[pinned A5 calibration revision](https://github.com/tonibohnlein/pypto/blob/2851f7051ee3d98c858868f36da28ed057977891/docs/en/dev/codegen/a5-vec-to-mat-calibration.md).
