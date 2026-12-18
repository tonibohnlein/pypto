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

AutoLayout and FIXPIPE writeback share the checks for physical NZ Acc
descriptors. AutoLayout separately proves its supported store window, and
the NZ backing view uses checked plane extents when converted to a 2-D ND alias.

## Analytical estimates

| Work | Estimate |
| ---- | -------- |
| Ordinary Vec arithmetic | The fallback divides elements by Vec throughput. A5 has measured loop rates for selected operations. Dense column expansion also has issue terms per row and per register chunk where the backend specifies them. |
| Cube MAD | Target issue overhead plus the number of M, N, and K fractals, scaled by the dtype's passes and target throughput. M and N use 16-element blocks. K uses the target's fractal byte width divided by the operand byte width. |
| ND load into Mat | Payload bytes divided by contiguous or strided bandwidth. The per-row, per-C0 addressing term is currently zero on both targets. Short strided rows pay a penalty based on the gap to the target's access granularity. |
| NZ load into Mat | Batch count times valid rows times column blocks times 32 bytes, divided by NZ bandwidth. The window must fit the target's addressing encoding. The model has a per-extra-burst issue term, currently zero on both targets. |
| Materialized GM input pack | Fixed setup plus payload bytes divided by the packing rate. |
| Vec transpose | A5 estimates indexed access and issue work for a physical transpose. The fallback charges setup and two payload transfers. An eligible transpose view costs zero cycles. |
| A5 flat Vec repack | The ordinary NZ loop depends on the row and panel counts. Direct ZN uses indexed gathers. The formulas below apply to full tiles. |
| Vec-to-Mat transfer and subsequent move | Payload transfer uses an independent estimate of 129.7 bytes per cycle. A split reader pays for one lane. The Mat-to-operand move uses its own MTE1 estimate. |

Repeated Mat loads can receive a modeled L2 reread discount on traffic beyond
the source footprint. Extra issue cycles still apply on every invocation. The
cost estimates describe the compiler's objective. Elapsed time also depends
on overlap, synchronization, memory behavior, dispatch, and setup.

## A5 instruction and traversal estimates

The following rates use 1.65 model cycles per ns on Ascend950PR. A service
rate from a repeated loop estimates work under that dispatch protocol.
It does not predict the latency of a whole kernel.

- Full FP16/BF16 Mat-to-Left/Right loads aligned to 16 elements in both
  dimensions cost `3 + bytes/256` with either setting of the transpose bit.
  The A5 MAD work for those types uses `min(m,n) × max(m,n,3) × k`, where
  m, n and k are the corresponding dimensions rounded up in units of 16.
  The existing issue overhead is unchanged. For fixed operand types and
  dimensions the MAD cost is common to both input orientations.
- For a dense ordinary pack from R × C, let w be bytes per element,
  `P = Cw/32` and `Q = ceil(P/8)`. One panel costs `37 + R` at either
  pitch. Otherwise plain NZ costs `16 + R × (P + 0.47Q)` and RowPlusOne
  costs `27 + 1.45RQ`. The latter can underestimate wide rows. Padding
  still consumes UB at every pitch where it is present. A matching explicit
  ZN gather costs `44 + RC × (max(w,2)/256 + f × gcd(Cw,128)/128)`, with
  f = 0.5 for bytes and 0.25 for halfwords and words. This estimate alone
  does not introduce a new conversion.
- For dense FP16/FP32 TADD, TSUB and TMUL, let R × C be the physical
  rectangle seen by the instruction and w the element size in bytes.
  A plain NZ backing of logical shape M × N uses `[N/C0, M × C0]` with
  `C0 = 32/w`. The row loop costs `18 + R × max(5 + Q, 2.1Q)` cycles for
  `Q = ceil(Cw/256)`. The flat loop costs `max(37 + P, 18 + 2.1P)` for
  `P = ceil(RCw/256)`. A single physical row already uses the flat loop.
  Once a multirow traversal is eligible for static views, the flat estimate
  must save more than one cycle to select it.
- The A5 emitter checks all inputs and the destination before creating
  operation-local, same-shape static views. They must have matching, fully
  valid dense rectangles, 32-byte row alignment, whole 256-byte registers
  across the payload and a representable 16-bit repeat count. Vector loads
  read whole registers even when stores are masked. Subviews, uncertain
  validity, shifted overlaps and unproven handles retain their original
  descriptors. A repeated operand uses one alias. Other consumers keep
  their original validity. These views require no additional storage.
  With PyPTO memory planning, consecutive allocations may reuse a UB address
  while retaining separate descriptors. A validity update to the earlier
  allocation then leaves a later independently defined descriptor eligible.
- Layout extraction and PTO emission use the same backend traversal query.
  Layout extraction applies it after resolving validity updates and projected aliases. Private conversions supply the actual local
  operands. Emission rechecks the final storage plan and may decline a view.
  Matching multirow FP32-to-BF16 round-to-nearest-even casts keep the row
  estimate with two output bytes and a rate of 2.75 instead of 2.1.
  Other operations keep their fallback.

An automatic unsplit FIFO can accept the row-major transpose view of
a column-major Vec source. The implementation packs that physical shape
into NZ, transfers the NZ slot, and reads the Mat slot through its ZN
transpose view. This option requires full aligned FP16/BF16 tiles, an
unconstrained Mat slot and compatible operand loads for every reader.
The configuration charges its private pack and UB footprint for either
plain or RowPlusOne NZ. This route requires a DN source and a ZN result
and is mutually exclusive with a direct register write. The ordinary
repack and shared-copy choices remain available. Explicit slots, split
protocols and partial windows keep their existing contracts.

## Physical transposes and views

A logical rank-two Vec transpose can use a view when the actual source
and result have opposite flat layouts. Extraction checks that both spans
are dense, fully valid and immutable, with no slices, pinned storage or
validity updates. A view cannot request a newly materialized input.
The physical transpose remains available. The solver retains the original
storage bound to cover the longer input lifetime. For example, a Cube
write in DN followed by a row-major transpose view may replace an ND
write followed by a physical transpose.

For a dense physical A5 `TTRANS`, let R and C be the instruction's input
dimensions after any view and w the element size in bytes. Set
`a = min(R,C)`, `b = max(R,C)`, `k = a × ceil(b / (256 / max(w,2)))`
and `u = R × C × gcd(a × w,128) / 128`. In addition to the configurable
fixed cost, the Ascend950 estimate in model cycles is

- Scatter (R < C) costs `32 + 2.5 × k + f × u`, with f = 5 below four bytes and 1 otherwise.
- Gather (R ≥ C) costs `60 + 1.1 × k + u`.

The 128-byte period fits the indexed UB pitch. It says nothing about GM
cache lines or legal alignment. The calibration used full tiles of one,
two and four bytes on Ascend950PR at 1.65 model cycles per ns. Mean absolute
percentage error on 73 additional dense cases was 1.36%. Strided subviews
and targets without this calibration retain the byte-based estimate.

## A5 Cube-to-Vector writes

An unannotated Acc-to-Vec move receives ND by default. On an automatic,
unsplit, one-way pipe with one eligible transfer, the same move may instead
produce DN directly, or FP32 NZ when all users accept the boxed DMA
representation. The pipe has a single physical mode. Multiple messages
cannot select independent modes on it. Explicit descriptors stay fixed.
Any downstream conversion still competes at its usual cost. A pointwise
kernel expecting a flat panel view cannot consume the boxed tile directly.

For an unconverted 32-bit M × N move, the preliminary Ascend950PR estimates
in model cycles are `33 + M × R(N,64) / 32` for ND,
`36 + N × R(M,32) / 32` for DN and `30 + M × N / 32` for NZ.
`R(x,b)` is x up to b/2 and otherwise rounds x up to a multiple of b.
These steps estimate work on the active extent. They do not increase the
allocation or constrain the candidate shapes.

The fit uses the per-message slope of repeated full-tile transfers on a
two-slot pipe. The shared rate of 0.019 ns per element and setup terms of
20, 22 and 18 ns use a nominal conversion of 1.65 model cycles per ns.
The fit covers aligned full tiles with dimensions divisible by 16.
Other geometries are extrapolations. Varying legal UB offsets and row
strides independently did not establish a placement penalty. The cost of
a separate Vector transpose or GM store may still depend on stride.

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

Extraction prunes unsupported ordinary layouts and establishes a fallback
before admitting native writer pitches. Each pitch must serve every reader
with compatible storage and execution counts. Final pricing fills in the
native writer, fallback, and private adapter charges for that fixed catalog.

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

Native producer discovery records the register operation and numerical mode
used by pricing and writeback. The FP32 narrowing variants require saturation
off and preserve RINT or ROUND. Column add zeroes inactive lanes. The tail
gather and NZ store operate on the same active lanes.

A callee reached through different GM bindings can use direct native
production when its local producer and all readers pass the same proofs.
Identical choices share a kernel and its synthesized helper. A different
pitch or a repack choice uses a separate variant with its own backing.
Multi-binding callees keep ordinary lowering for authored VF writers and
split peers, whose helper or pipe ownership can extend outside the cloned
body.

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
The transpose route is enabled for plain `tile.matmul_mx` readers.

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

The default CMake build with testing enabled builds the native probe.
For the Python unit tests, pass `--require-auto-layout-probe` to require an
executable probe. Set `PYPTO_AUTO_LAYOUT_SOLVER` when using a different build
directory.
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
`explain-vec-to-mat` verifies each selected handoff against the emitted
instructions. When several bindings reuse one specialized function, each
binding's selected configuration is checked against that function's handoff.
Bindings share a variant when their emitted layouts and implementations agree,
including physical FIFO pitch and local adapters. Modeled prices do not affect
that comparison.

The C++ `ApplyLayoutAssignment` entry point completes partial assignments from
the extracted catalog. Omitted backings prefer the authored layouts where
possible. A join can carry the layout already shared by its branches. Explicit
GM layout requests still require a supported ABI, and Vec capacity is checked
before writeback.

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
