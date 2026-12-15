# LowerTileToBuffer Pass

Converts planned device Tile SSA into explicit Buffer operations at the final
device representation boundary. PTO codegen receives allocation handles and
destination operands directly.

## Default whole-kernel selection

`enable_buffer_ir` is a bool and defaults to `True`. The normal pipeline runs
`SelectBufferIRFunctions` immediately before `MaterializeSemanticAliases`, after
`InitMemRef`. Selection is recorded in the function's `buffer_ir_selected`
attribute and is never recomputed after storage rewrites. Only selected functions
receive Buffer storage legalization, storage verification and final conversion.
Unselected functions retain the Tile pipeline. Codegen dispatches by final function
stage, so one orchestration can call both representations with unchanged Submit
results and dependencies. Final structural, SSA, type and call checks cover the
whole program. A selected kernel's compilation, verification or execution error
propagates; there is no catch-and-recompile fallback.

The default a2/a3 rollout accepts statically sized rank-2 dense Vec and ordinary cube kernels
with PYPTO, DSA_RP and PTOAS planners. Physical rows must be 32-byte aligned;
valid extents may be static partial rectangles or supported runtime rectangles within the physical shape.
Elementwise Tile operands and their destination must have matching physical shapes
and valid extents; matching valid extents alone do not qualify.

Packed ND GM tensors may have a leading `INDEX` shape symbol and a static
minor extent greater than one. The original runtime extent is preserved; the
minor extent still determines the row stride. Selection and direct emission
share this geometry check. Dynamic minor extents, nontrivial leading shape
expressions and narrower integer shape symbols remain outside this capability.

The direct Buffer emitter uses the existing tensor-shape ABI: tensor pointers,
explicit scalar arguments, deduplicated implicit shape symbols, then SPMD
identities. A shape symbol already passed explicitly is not appended again.
This descriptor support does not prove access bounds or synchronization demands;
the caller must satisfy the original tensor/window contract, and autosync still
requires its separate range, access and occurrence proofs.

Stores with an explicit `shapes` operand retain Tile IR. The default Buffer
store recipe accepts only the three-operand form; selection rejects the explicit
partition form before storage planning rather than failing during final lowering.

| Operations | Element types |
| ---------- | ------------- |
| Ordinary packed ND GM load/store | FP16, BF16, FP32, INT32 |
| fillpad (zero, full columns, placed A2/A3 Vec) | FP16, BF16, FP32, INT32 |
| Atomic-add Acc writeback to packed ND GM | FP32 source and destination, A2/A3 |
| add, mul | FP16, FP32, INT32 |
| sub, div, maximum, minimum, abs, exp, sqrt, neg, relu, log, recip | FP32 |
| rsqrt (default precision or high precision with explicit workspace) | FP32 |
| adds, subs, muls, divs, maximums, minimums, lrelu, full | FP32 |
| row_max, row_sum, row_min, row_prod | FP32, positive static valid |
| row_expand_add/sub/mul/div/max/min | FP32, positive static valid, contiguous column carrier |
| col_sum/max/min/prod | FP32, positive static valid, sequential reduction |
| col_expand_add/sub/mul/div/max/min | FP32, positive static valid, single-row carrier |
| transpose | FP32, full-valid dense rank-2 matrices |
| concat | FP16, BF16, FP32, INT32, full-valid 32-byte-aligned row-major Vec tiles, equal rows, disjoint destination with summed width |

A2/A3 `TCONCAT` uses block copies without numbered flags or implicit workspace.
Column-broadcast multiply accepts aligned, full-valid, constant-offset one-row windows.

For aligned rank-2 Vec buffers with full valid columns, zero `fillpad` copies
the active rows into disjoint storage and fills the remaining rows with zeros.
A runtime-empty input uses a full-destination zero fill. The full-valid result
keeps its zero pad mode through supported casts and stores. The recipe requires
placed storage from the PYPTO or DSA_RP planner and accounts for reads within
the complete source allocation and writes to the complete destination.

Minimum `fillpad` accepts runtime rows and columns proved positive and within capacity.
For a full FP32 Vec source narrowed by `set_validshape` to a fixed positive row count
and an unproved signed width, the compiler can defer the setter if the narrowed
alias feeds only minimum fills. The same kernel checks the original width. A positive
width copies the prefix up to the physical column capacity and pads the remaining cells.
A nonpositive width fills the entire destination with the native minimum value, negative
infinity. The empty path reads no source data and issues no native valid-shape update.
A matching ceiling-division guard can prove a positive tail width for a signed tile
ordinal when the original numerator, product and subtraction fit their machine types.
Tensor addressing still requires its own index bounds.
An outlined leaf prefers the direct native fill when every caller proves the width's range.
For a guarded tail whose width depends on that range, selection retains the original capped width and takes its maximum
with one. This equals the original value on every admitted call and lets standalone Buffer
verification recover the bounds from the scalar IR. A caller with an unknown range prevents
this specialization.

For full-column padded row prefixes, row max/sum, row broadcast subtract, exp, Vec copy and BF16/FP32
cast preserve the active rows. Vec copy uses one aligned vector-pipe burst on disjoint placed buffers, rounding contiguous FP32 column copies to whole blocks.

Scalar parameters use the existing scalar ABI; element operands receive explicit
conversion during lowering. `full` followed by store also qualifies without a
load. BF16 transfer support does not include BF16 arithmetic or fill. `recip`
requires a distinct destination, enforced by storage legalization and verification.
Precision attributes retain their existing native policy. GM return aliases must
resolve to parameters whose types match the declared results, including TensorView
metadata; kernels with mismatched return views retain Tile IR.

Atomic-add writeback retains the same transfer window and adds a read of that
GM window to the existing write. The registry resolves the data mode from the
actual call while metadata and operand classification stay fixed. Selection,
lowering, native emission and synchronization share the mode qualification;
ordinary stores remain write-only. Vec atomics, converted destinations,
non-default phases, cache policies and FIX pre-operations remain unavailable.

This selected native contract is pinned to PTO-ISA
[`TStore.hpp`](https://github.com/hw-native-sys/pto-isa/blob/5487a6b0e8d9bd3653dbee8d7c874c667ee8db2f/include/pto/npu/a2a3/TStore.hpp)
and [`tstore_common.hpp`](https://github.com/hw-native-sys/pto-isa/blob/5487a6b0e8d9bd3653dbee8d7c874c667ee8db2f/include/pto/common/arch/memory/tstore_common.hpp).
The default two-operand Acc implementation enables atomic mode, issues the
unchanged FIX transfer and restores ordinary mode, using no temporary storage
or numbered events. The documented
[atomic configuration ordering](https://asc.gitcode.com/api/SIMD-API/c_api/atomic/key_features.html)
guarantees configuration before the subsequent transfer; it does not complete
earlier transfers or synchronize other workers. Required local GM conflicts
remain dependencies. The caller must initialize the destination and establish
task-level visibility and inter-worker ordering where required. Host-model
validation and generated C++ do not establish deterministic floating-point
reduction across workers or native/device qualification.

With `high_precision` omitted or false, `rsqrt` uses the dense unary recipe
with a disjoint destination. With `high_precision=True` and an explicit
workspace, the FP32 recipe emits the three-operand `TRSQRT`. On A2/A3 the
implementation writes one 32-byte block at the scratch address and reads it
back for division. The scratch tile can have a partial valid rectangle because
the instruction takes its data pointer and uses the destination's valid extents
to control the computation. The scratch storage must cover the block and be
disjoint from both data operands. [A2/A3 implementation](https://github.com/hw-native-sys/pto-isa/blob/83b1b2b5/include/pto/npu/a2a3/TUnaryOp.hpp#L300).

Runtime-valid descriptors use
the existing per-use metadata restoration and positive-extent guard; an empty
valid region does not execute the native unary operation. Host tests cover
positive numerical inputs, empty/partial/full valid regions, storage aliases,
and generated C++; they do not establish native accuracy or device behavior.

Stores with an explicit `shapes=` partition also retain Tile IR. The Buffer
store recipe currently derives its partition from the source valid shape and
does not carry the separate partition operand, even for rank-2 destinations.

The FP32 row recipes accept dense allocation-backed matrices and static positive
valid extents. Reductions write a column-major `[R,1]` destination whose physical
rows are a multiple of eight. Broadcast reads that column vector and preserves
the matrix's physical shape and valid rectangle. Reduction scratch is an explicit,
full-valid FP32 tile covering the source's physical shape. It remains an explicit
operand during planning; Buffer IR declares its write effect. Reduction source, scratch and destination
must be disjoint. Broadcast may reuse its matrix exactly, but never its column
vector. A column vector retains its typed descriptor when storage addresses are
reused; it is not reinterpreted as a row-major window.

The selected A2/A3 column-broadcast implementations (`sub`, `div`, `mul`) also
use an implicit native workspace. The shared backend synchronization contract
declares read/write access to the conservative Vec byte enclosure
`[184 KiB, 192 KiB)`. Exact analysis adds this effect to the same physical byte
domain as placed buffers; it does not invent a disjoint scratch root. Its
minimum-demand guarantee is relative to this selected enclosing access model.
Conservative analysis includes the effect in its Vec class, including retained
child entry and pending-exit summaries. Neither interface claims exact native
scratch selectors.

Valid native operand placement is a separate premise: a broadcast's own inputs
and destination must not overlap its implicit workspace. Ordinary A2/A3 planning
enforces the 184 KiB user-allocation ceiling. Exact import additionally refuses
explicit operand address hulls whose separation from this workspace is unproved.
An earlier or later operation may still access the same bytes and must participate
in inter-operation conflicts. Coarse conservative effects do not prove native
operand validity or invent disjointness within a compound instruction.

This binding follows pinned PTO-ISA
[`5487a6b0`'s `TRowExpandBinOp.hpp`](https://github.com/hw-native-sys/pto-isa/blob/5487a6b0e8d9bd3653dbee8d7c874c667ee8db2f/include/pto/npu/a2a3/TRowExpandBinOp.hpp)
and [`constants.hpp`](https://github.com/hw-native-sys/pto-isa/blob/5487a6b0e8d9bd3653dbee8d7c874c667ee8db2f/include/pto/common/constants.hpp).
For fewer than 256 active rows, at most 32 broadcast repeats occupy 256 bytes
each; larger rows use chunks of at most 30 repeats. Internal barriers protect
each workspace fill before its use, but the final arithmetic may remain pending
when a later invocation overwrites that workspace. Thus distinct user operands
alone do not remove inter-call synchronization. Empty numbered-event claims
do not mean an implementation has no implicit memory effects.

The same pinned-source audit distinguishes other native variants: admitted
FP16/FP32/BF16 casts do not select integer-narrowing scratch paths, and admitted
Mat-to-operand extracts do not select the Vec-to-Vec widening scratch path.
Those exclusions remain explicit admission boundaries. Host checks compare the
declared enclosure, actual commands and reuse; they do not establish device
behavior or prove that every enclosed byte is physically accessed.

Full-valid FP32 column vectors `[M,1]` can load/store packed GM `[R,1]` tensors
through the existing DN-to-DN native transfer. The shared qualifier requires
`M % 8 == 0`, `M <= 2097151 / 4`, static `R >= M`, and
`R <= INT32_MAX / 4` to preserve native
signed-int byte-stride arithmetic. Existing tensor-view emission selects DN
without changing physical addresses: the only column is contiguous. Loads and
stores preserve original row offsets and allocation identity; no transpose,
extra payload, scratch or flags are introduced. A column slice of a wider GM
tensor, dynamic GM row bounds and partial-valid columns remain unavailable.
Those cases need a distinct footprint/layout certificate, not descriptor
reinterpretation by assumption. The 2201 aligned-copy contracts permit
byte-aligned GM addresses while requiring 32-byte UB addresses and a maximum
2097151-byte burst; GM row offsets need not be multiples of eight. See the
[GM-to-UB](https://asc.gitcode.com/api/SIMD-API/c_api/vector_data_move/asc_copy_gm2ub_align/asc_copy_gm2ub_align_arch_2201.html)
and [UB-to-GM](https://asc.gitcode.com/api/SIMD-API/c_api/vector_data_move/asc_copy_ub2gm_align/asc_copy_ub2gm_align_arch_2201.html)
contracts (documentation build `166fc2913e15`). The selected pinned pto-isa
`5487a6b0` DN-to-DN implementations use the corresponding aligned-copy
intrinsics. Physical UB allocation alignment remains an existing placement
precondition. Host tests include GM row offset one; device qualification is
separate.

This supports the complete `row_max -> row_expand_sub -> exp -> row_sum ->
row_expand_div` softmax chain. Row recipes in kernels with runtime/empty valid
state, window operands, other dtypes or other reduction operations retain Tile
IR. Empty reduction axes do not inherit the elementwise no-data behavior.
`row_expand_add` uses its two-input contiguous-column form; the optional scratch
and packed row-major carrier forms remain on Tile IR.

Column recipes reduce the first axis into a row-major `[1,C]` destination, then
broadcast that single row over a matrix. For example, `col_sum(source)` followed
by `col_expand_add(source, row)` lowers to `buffer.col_sum(source, row)` and
`buffer.col_expand_add(source, row, destination)`. Physical columns are aligned
to 32 bytes; the carrier preserves the source's physical and valid column counts.
Reduction output is disjoint from its source, while broadcasts may reuse their
matrix exactly but never overwrite the carrier. These forms require dense FP32
allocations and positive static valid extents. The optional-scratch binary-tree
`col_sum`, window operands, dynamic/empty domains, and other dtypes remain Tile.

Dense FP32 `transpose` reuses the scratch created by `FlattenTileNdTo2D`.
Lowering removes the logical axis operands and emits
`buffer.transpose(source, scratch, destination)`. Every descriptor is full-valid
and row-major, with 32-byte-aligned physical rows; destination dimensions swap
the source dimensions, while scratch must match the source shape exactly.
Scratch is write-only, and all three operands must occupy disjoint storage.
Strided windows, partial/dynamic valid extents and other dtypes remain Tile.
Both IR paths use the shared native `pto.ttrans` spelling and operand formatter;
Buffer codegen performs no allocation or scratch sizing.

Cast/compare/select chains also qualify with positive static valid extents and
allocation-backed dense operands. `cast` supports FP16 to FP32 and FP32 to FP16
with `none`/`rint` rounding and saturation off; both directions require disjoint
storage on A2/A3. BF16 to FP32 and FP32 to BF16 also support `none`/`rint`,
and additionally `round` (nearest, ties away from zero). Widening BF16 is exact.
These paths keep saturation off, matching physical/valid shapes and disjoint
source/destination storage; they require no conversion scratch. Other dtype
pairs, modes, and explicit cast scratch remain Tile.

`cmp`/`cmps` support FP32 and all six comparison modes. Their UINT8 predicate
has one bit per value, least-significant bit first: physical columns are
`round_up(ceil(C / 8), 32)`, valid columns are `ceil(valid_C / 8)`, and rows
match the values. Mask and value layouts are independently validated.
`sel`/`sels` consume that mask and matching FP32 values. A2/A3 scratch is
full-valid UINT32 `[1,16]` for `sel`, or FP32 `[1,C]` for `sels`. Its write
effect and disjointness constraints are explicit; the destination may exactly
reuse a value input but must be disjoint from mask and scratch. Unsigned
predicate/workspace descriptors do not enable unsigned GM transfers or arithmetic.
Runtime/empty valid state and window operands remain outside this rollout.
Torch replay packs and unpacks the predicate bytes and preserves physical
UINT32 scratch widths when allocations share storage.

Indexed `gather` accepts full-valid dense FP16/FP32/INT32 sources, INT32
indices, and explicit INT32 scratch matching the index shape. The result has
the index shape and source dtype. Indices address flattened physical elements;
nonnegative in-bounds indices are a caller precondition, checked by Torch replay.
Gather scratch is writable and disjoint from the source, indices and result;
its result is also disjoint from every input.

Indexed `scatter` accepts FP32 values and INT32 indices with matching
physical and positive static valid shapes, including partial source rectangles.
Its destination must be full-valid and disjoint from both indexed reads.
Native scatter clears the complete destination before ascending row-major
indexed writes; duplicate indices retain the last value. Default selection
therefore requires a fresh `full(0)` destination consumed only by this scatter
in the same loop region. Nonzero bases, live old aliases and window operands
retain Tile IR. Destination preservation is expressed by the existing
zero-base scatter, written-mask comparison and select chain; it is never
reconstructed by the emitter. Mask/byte-offset gather, mask scatter and
other multi-result operations remain outside this indexed rollout.

Structured If/For/While regions may carry Tiles, scalars and aliases of one GM
parameter. Both branch arms must resolve a GM result to the same parameter;
loop backedges must preserve the initial GM alias. For loops require an INDEX
induction variable and a provably positive constant step. Dynamic/negative steps,
changing GM aliases, region-local returns, unsigned scalar arithmetic and device
helper calls remain outside the default contract. Tile carry copies are planned
before lowering; scalar yields assign simultaneously, including swaps in Torch
numerical debugging. Block and subblock queries use their existing Buffer recipes.

Vec slices with static or runtime offsets, including nested slices, keep their parent's row pitch.
A full-valid slice with the same shape, zero offsets, and identical view and storage
aliases its source directly. Subsequent slices and valid-shape setters retain that source's
window provenance.
Reshape and reinterpret preserve equal physical bytes and require dense source
row pitch, including single-row sources. Vec assemble requires a non-window target and matching source/target
row pitches. An overlapping source is preserved by an explicit copy of its
full typed parent before planning, followed by reconstruction of the source
window; an exact self-write or provably disjoint static byte spans need no snapshot.
The disjointness proof uses inherited row pitch and includes gaps between rows,
matching the verifier's conservative storage ranges. It compares shared allocation
origins and byte offsets across chained assemble results, without changing the
logical parent used for an overlapping-source snapshot. Arithmetic destinations cannot
reuse the storage family of a window they read. Symbolic cumulative offsets are
bound once at each slice definition and reused when rebuilding a snapshot;
a static child never makes its dynamic parent's storage range precise.
Runtime bounds remain caller preconditions. Vector base addresses must be
32-byte aligned: for FP32, a column offset such as `block * 8` preserves
alignment. Selection proves alignment from scalar SSA arithmetic and inherited
row pitch for every slice and assemble destination, including slices with explicit
valid shapes. Unproven alignment retains Tile IR; earlier slice canonicalization
may materialize ordinary slices before selection.

Static dense Vec reshape supports repeated views of one planned allocation. Static nonnegative MemRef offsets must be
32-byte aligned. Lowering verifies allocation capacity and window bounds; a
selected malformed window fails instead of falling back to Tile IR.

The ordinary cube path uses GM -> Mat -> Left/Right -> Acc -> GM, with
`move`, `extract`, `transpose_view`, `matmul` and `matmul_acc`. FP16/BF16/FP32
operands accumulate in FP32; INT8 operands accumulate in INT32. Literal and
runtime `init_cond` select initializing or accumulating writes. Wider Acc valid
regions use a product-shaped descriptor over the same storage. Matrix region
carries must preserve one storage alias; arbitrary matrix carry copies, MX,
scaled/quantized writeback and other workspace operations remain excluded.

On A2/A3 with PyPTO or DSA_RP placement, a group with one ordinary no-split
cube-to-vector FIFO can select Buffer IR for both device endpoints. The pop borrows
storage from the initialized local reserve. Free returns a FIFO credit to the producer.
The existing GM workspace and pipe initialization supply the transport. The
selector keeps the whole group on Tile for partial payloads (besides the empty
replay lane), split transport, typed epilogues, or PTOAS-managed placement.
Each pop and its release must stay in one straight-line region. A live borrow
across a loop or conditional keeps both endpoints on Tile. This includes guards
that lowering generates for runtime valid extents. Setting the valid shape of a
borrowed view or using a borrowed tile as an assemble destination also keeps the group on Tile.
Torch debugging models fractal layouts and shared addressed matrix storage,
including transpose relabels and product views. Only complete untouched Acc
boxes have defined preservation outside a partially valid product.

A uniform `pl.MemRef(slots=N)` can lower to one `buffer.alloc_multi`. Each use selects
a whole slot with `buffer.slot(group, index)`; an index such as `i % 3` remains inside
its loop. The region retains its placed base under PYPTO and DSA_RP. PTOAS receives
an addressless region. All slots must share their descriptor and static valid extents,
and each physical slot must satisfy the target alignment. The selector keeps kernels
with distinct co-live loop slots, partial slot views or loop-carried handles on Tile.
For addressed rings, allocation sizes in the same memory space must preserve the
native base alignment under any placement order. A dynamically slotted source or
result of `tile.gather_compare` also stays on Tile with addressed planners because
the storage verifier needs concrete bounds for its simultaneous operands.

A5 retains Tile IR until its default rollout has clean runtime acceptance.
Other reductions, runtime-offset relabels, window region carries, strided relabels,
assemble with incompatible pitches or window targets, helper ABIs and
cross-core resources outside the supported cube-to-vector FIFO path (including split transport,
vector-to-cube transfers, and typed epilogues) remain Tile in the normal pipeline. A symbolic allocation
requiring several differently shaped or typed window parents also remains Tile,
as does slicing a relabelled window. Existing production
recipes may support more through explicit low-level pass pipelines; their
availability alone does not widen default acceptance.

```text
Default / True: load -> add -> mul -> store  => Buffer
Default / True: FP32 softmax with explicit scratch => Buffer
Default / True: load -> col_sum -> store     => Tile (whole kernel)
False:          all kernels                 => Tile
```

Use `PassContext([], enable_buffer_ir=False)` for the legacy path. JIT keys
include the bool and a Buffer semantics version; nested dump/profiling contexts,
precompile workers and debug recompilation preserve the effective value.

## Shared native emission

Tile and Buffer resolve operands separately, then share
`pto_ops_detail::FormatInsOutsClause` for explicit SSA/type pairs and ordered
outputs. Conversion/compare attributes go inside `ins`; `FormatPrecisionAttribute`
places precision selectors after `outs`. Neither formatter discovers storage,
constructs views, allocates scratch or changes operand types. Tile callbacks
still resolve those decisions first; Buffer operands arrive already explicit.

`GetPtoNativeOpSpec` supplies common elementwise, axis-compute and transpose
instruction names plus precision attributes to both paths. It is emission metadata, not a support registry:
target, dtype, layout, aliasing and default-selection checks remain separate.
Adding a native spelling does not enable a new Buffer form. Other operator
families retain their specialized emitters.

## Runtime-valid default selection

Runtime valid shapes are enabled for Vec load/store, `set_validshape` with an
assigned result (including windows), and matching-shape elementwise recipes
from the table above. Standalone setters retain Tile IR because conversion needs
an explicit logical result. Valid expressions must match structurally across
arithmetic operands and result; two `-1` descriptor dimensions alone do not prove
matching runtime values.

For FP32 row-prefix loads, guarded full-width single-row consumers can qualify
same-shape binary operations such as multiply and maximum over a dense zero-filled copy. Each
observed row must be proved nonnegative and below the original valid row count
at its use. The GM load keeps its original valid extent, and the ordinary Vec
layout checks still apply to pitched inputs. Unguarded rows, full-result stores,
and unqualified uses of shared storage fall outside this guarded-row proof.

A full-valid FP32 `add` can consume a right operand with an unspecified
tail when its prefix comes from a fresh partial load through zero-preserving
cast, square, row sum, or contiguous reshape operations. The Buffer candidate
materializes a separate zero-padded operand at the addition and keeps the
original producer extent and full destination extent. A clipped view of a
previously defined value does not qualify. Zero padding supports a dense row
prefix or a column prefix within one FP32 row of at most one vector repeat.
An empty prefix produces a full tile of zeros without reading the source.

A logical vector of capacity `[C]` uses a physical Vec tile of shape `[1,C]`,
including when reshape produces the vector. A rank-one GM transfer of `n`
elements uses the one-dimensional partition `[n]`. Its local tile has active
extents `[1,n]`. For a runtime length, both native valid fields are mutable,
and lowering establishes those two values before the transfer.

Each data consumer restores its allocation-backed operands' logical valid
extents. An old SSA value therefore keeps its original valid rectangle after a
setter creates another value over the same bytes. There is no cached metadata
state across branches or loops. A window setter reconstructs an independent
view from the original parent and offsets; it neither mutates the source view
nor adds the offset a second time. Relabelled-window setters retain Tile IR.

Structured If/For/While supports runtime-valid allocation-backed Tile carries
whose valid expressions stay the same at entry, yields and results. Changing
valid extents travel as ordinary scalar SSA: select or carry the extents, then
apply `set_validshape` to canonical storage at the use site. Scalar swaps are
simultaneous, and zero loop iterations preserve the initial scalar state.
The DSL rejects reassignment of a Tile to a different valid-shape type; conversion
does not invent a Buffer-valued phi or export a branch-local view. Window Tile
carries, nested dynamic-valid windows and dynamic-valid relabels remain outside
default selection.

An A2/A3 Vec `assemble` can insert a runtime-valid prefix into a full-valid target
when both tiles have dense block-aligned rows and disjoint storage. Both offsets
are literal and the column offset is block aligned. The full source capacity must
fit at those offsets. For FP16, BF16, and FP32 sources, lowering can specialize up
to four valid rectangles inferred from scalar SSA branch yields. Each nonempty
case uses a source view with literal valid extents and emits `TINSERT`. Its block
copies and masked tail preserve every untouched destination element. Empty cases
leave the target intact. Unproved extents and the one-element native scalar case
retain Tile IR.

Native scalar swaps rely on the pinned PTOAS release to preserve parallel-copy
semantics for loop yields ([PTOAS #1622](https://github.com/hw-native-sys/PTOAS/issues/1622)). Acceptance checks execute the generated kernels: correct
Buffer IR and successful native compilation alone do not establish numerical
correctness.

For example, `narrowed = pl.tile.set_validshape(loaded, 16, cols)` can be stored
before reading `loaded` again: the second read restores `loaded`'s original
rectangle. For a window, a later setter may widen valid extents within the same
physical window, provided the newly exposed data was initialized earlier.

Allocations use two dynamic descriptor dimensions when metadata can change;
windows retain their per-axis static/dynamic descriptors. PYPTO only merges a
dynamic allocation with compatible full-capacity typed roots. Independent
allocations may still reuse physical addresses after their lifetimes end.

An extent may be zero: allocation metadata is updated, but load/store/arithmetic
execute only when both valid extents are positive. Dynamic-valid subviews are
materialized at their guarded consumers, so the empty path never constructs an
empty native subview. Constant-empty operations are removed before constructing
Buffer calls. Views never escape the guard, and no Buffer-valued phi is introduced.
Lowering and PTO emission reuse dominating integer bounds when they prove the
actual extents positive. A comparison such as `0 <= start < stop` can prove a
clipped `stop - start` extent positive when the subtraction fits the scalar
type and the clipping limit is positive. Metadata writes and payloads keep
their original order.
This does not initialize data when valid extents grow. Nonzero runtime extents
must still fit the physical window, and reads must refer to initialized data.

`tests/st/runtime/ops/test_buffer_views.py::test_default_dynamic_buffer_windows`
uses the public default JIT path across three planners, changing offsets and
empty/partial/full valid rectangles within one compiled artifact. It checks
untouched sentinels and the Buffer/native artifacts used for execution.
`test_default_dynamic_buffer_state` adds old aliases, window setters, branch
joins, For/While carries and changing scalar valid state, including zero
iterations and simultaneous swaps, across FP16/FP32/INT32 and all three planners.

## Placement and API

Construct and run the default pipeline in the same context:

```python
from pypto import passes
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

with passes.PassContext([], enable_buffer_ir=True):
    manager = PassManager(OptimizationStrategy.Default)
    lowered = manager.run_passes(program)
```

`LowerTileToBuffer` runs after `MaterializeValidShapeSymbols`. Storage repair
and `VerifyTileStorage` precede address placement. PYPTO and DSA_RP provide final
effective byte addresses; PTOAS provides allocation identities without addresses.
The pass rechecks storage closure even when automatic verification is disabled.
Addressed planners additionally check effective-range overlap.

Custom pipelines can call `passes.lower_tile_to_buffer()` once the same storage,
SSA, return normalization, and device/orchestration separation invariants hold.
`NoNestedCalls` is also required: run `FlattenCallExpr` before this boundary.
The pass produces `BufferIR` and invalidates properties describing Tile storage.

### Authored GM synchronization

A3 FFTS setup, whole-GM cache invalidation and fencing, hard MIX rendezvous,
and literal cross-core events retain their original call sites in Buffer IR.
The native FFTS setup uses the INT64 tensor as a scratch pointer.

With conservative PyPTO synchronization enabled, an original mixed Group
can receive one atomic decision for its two local plans. The authored
whole-GM cache invalidation, fence, hard MIX and final invalidation form a
publication boundary for cached scalar reads. Qualification proves fresh FFTS
scratch at the original launch and checks each raw read against all potentially
aliased writes in its phase. The planner derives dependencies for the ordinary
local payloads and leaves the authored cross-core event stream in place.

For ordinary GM transfers in these endpoints, a Group argument gets its own storage domain
when every reachable launch binds it to a fresh allocation distinct from all other accessed
arguments. Views retain their allocation origin. The remaining arguments share a conservative
domain, including external tensors that may alias. The local planner uses these domains when
deciding which completions a transfer needs.

## Representation example

The following notation abbreviates descriptors and scalar tuples:

```text
# Planned Tile input: lhs, rhs and total carry MemRef storage windows.
lhs = tile.load(A, (0, 0), (16, 32))
rhs = tile.load(B, (0, 0), (16, 32))
total = tile.add(lhs, rhs)
result = tile.store(total, (0, 0), Out)
return result

# Buffer output: allocs occur at the original allocation definitions.
# Each descriptor is Buffer[[16, 32], FP32, Vec].
a_buf = buffer.alloc((), address_a)
b_buf = buffer.alloc((), address_b)
r_buf = buffer.alloc((), address_r)
buffer.load(A, (0, 0), (16, 32), a_buf)
buffer.load(B, (0, 0), (16, 32), b_buf)
buffer.add(a_buf, b_buf, r_buf)
buffer.store(r_buf, (0, 0), (16, 32), Out)
return Out
```

The planner may already reuse an allocation; the example shows three distinct
windows for clarity. PTOAS omits the second `buffer.alloc` operand. Addressed
planners pass the final effective address exactly once. Buffer operations that
write a destination return `VoidType`; allocation returns the handle.

## Conversion contract

An indexed traversal collects storage from Tile variables, whose MemRefs have
been planned. Producer calls retain logical deduced types and do not establish
additional allocation identities. A second traversal replaces each Tile use
with its Buffer handle and rewrites supported calls. The maps remain private to
the pass; the output IR contains no conversion side table.

Existing storage definitions determine allocation placement. For addressless
PTOAS accumulators referenced entirely within one region, conversion places the
descriptor declarations at the first reference, preserving the producer's local
lifetime instead of extending it across loop backedges. Storage shared across
regions or carried by a loop retains its original dominating declaration.
Conversion adds
no scratch allocation, address assignment, or implicit transfer. An exact
self-copy is removed. Tensor return aliases are normalized to existing GM
parameters while parameter directions and the orchestration ABI are preserved.

Converted `InCore`, `AIC`, and `AIV` functions receive
`FunctionIRStage.Buffer`; orchestration functions remain unchanged. The pass
verifies its output and is idempotent. Failed conversion leaves the input
program unchanged. No functional Tile pass should run after this boundary.

Synthetic allocations inherit the source location of their indexed Tile handle when the original allocation has no location. This keeps native allocation diagnostics tied to the user source.

## Planned storage views

The `tile.alloc` byte capacity remains authoritative. When a root serves
multiple static descriptors or smaller windows, lowering declares one full-valid
`UINT8[capacity / 32, 32]` Buffer and creates explicit `buffer.subview` and
`buffer.reshape` aliases. Equal descriptor/window pairs share one SSA handle,
including separate Tile variables that name the same view. A single descriptor
covering the full allocation keeps the direct typed-allocation form.
Full-capacity members that need a window parent use that parent's typed
allocation; other interpretations reshape it. Static valid rectangles use
independent zero-offset subviews, so addressless PTOAS storage can preserve a
partially valid assemble target without a second allocation.

```text
# Planned allocation: capacity 4096, effective base address 8192.
# A dense FP32[16,32] member starts at effective address 8256.
root = buffer.alloc((), 8192) : Buffer[[128,32], UINT8, Vec]
window = buffer.subview(root, (2,0)) : Buffer[[64,32], UINT8, Vec]
value = buffer.reshape(window) : Buffer[[16,32], FP32, Vec]
```

Each alias definition occurs beside the original allocation. It reads descriptor
metadata without reading or copying data. The emitter serializes those exact
native forms and does not recover allocation sizes, choose view instructions,
or add storage. Logical `tile.reshape` disappears after its type and preserved
storage window have been checked; the indexed typed alias supplies its result.

For addressed planners, a member whose MemRef size equals the allocation capacity
must establish the final base address. Interior members alone are rejected:
their minimum address cannot prove where the allocation begins. A later
allocation-fact representation can remove this restriction. PTOAS uses symbolic
origin zero. Every view must fit within the original capacity, with static
32-byte-aligned byte offsets, byte counts and physical rows. Boxed views and
mutable view metadata remain unsupported at the allocation; strided windows
are defined where they are used (below).

## Windows: slice and assemble

`tile.slice` is a window of its source at possibly runtime offsets, keeping the
source's row pitch. Its offsets exist only where the slice is written, so the
window is defined there, not at the allocation, and a relabel of a window is a
`buffer.reshape` of it at the same place. `tile.assemble` writes in place: the
source is copied into a window of the result's storage, after copying the
target into the result when the planner gave them different storage.
When assemble enlarges the valid region, the preservation copy writes through
a view matching the target's original valid rectangle.

```text
# window = tile.slice(whole, [16, 32], [row, 32]); placed = tile.assemble(canvas, doubled, [16, 0])
window = buffer.subview(whole_buffer, (row, 32), (16, 32)) : Buffer[[16,32], FP32, Vec]
buffer.add(window, window, doubled_buffer)
placed_window = buffer.subview(canvas_buffer, (16, 0), (16, 32)) : Buffer[[16,32], FP32, Vec]
buffer.copy(doubled_buffer, placed_window)
```

Every lowered window carries its valid tuple, so PTOAS types each native
dimension from it. Constant valid extents must be positive and fit the window.
Each literal extent requires the same static result dimension, while a dynamic
result dimension requires a nonconstant extent.
Rank-reducing slices and zero-valid slice or assemble windows are rejected. PTOAS cannot legalize a
subview of a byte-root relabel. Full-capacity window parents therefore retain
typed roots; for other shared addressed storage, a window parent gets an alias
allocation at its planned address. A source that already is the assembled window was
written in place and needs no copy.

On A2/A3 AIC, `tile.assemble(..., pre_relu=True)` can write FP32 Acc to BF16
Mat through `buffer.insert`. Both tiles must have fully valid NZ layouts with
16-by-16 boxes. Offsets must be static, aligned to 16 elements on both axes,
and in bounds. The transfer applies ReLU to the accumulator before converting to
BF16 with nearest-even rounding. A partial update writes in place and preserves the rest of the Mat tile.
A full overwrite at zero offset can write to separate result storage.
Quantized inserts, empty or dynamically valid source windows, and partial
updates requiring a preservation copy do not qualify for this recipe.

`BufferIR` proves each window disjoint from the destinations written while it
is read. A runtime-offset window can only be placed within its whole source
window. When an addressed planner overlaps part of that range with such a
destination, lowering fails closed instead of guessing that the runtime offset
avoids it. The shared allocation constraints prevent this reuse for window
arithmetic in both PYPTO and DSA_RP, including explicit low-level pipelines
with runtime offsets.

## Runtime valid extents

A valid extent that is not a constant (or is the lane-1 `[0, 0]` sentinel)
makes both descriptor dimensions dynamic, because the native metadata update
writes both. The allocation starts with its physical extents, and every
operation that defines such a tile first states the extents it produces with
`buffer.set_validshape`; `tile.set_validshape` updates the shared handle
directly. Tiles that name the same storage window and differ only in valid
extents share one dynamic handle. Windows instead keep per-dimension static or
dynamic valid extents in their subview, because a view never takes a metadata
update. A dynamic tile must own its allocation; it cannot share a byte-view
root.

When arithmetic combines window and allocation handles with different valid
descriptors, zero-offset subviews give the operands and destination matching
per-dimension descriptors. Assemble uses the same bridge for its copy source.
These views preserve storage and use the current explicit valid extents; they
add no data copies or metadata updates to a window.

Statically qualified casts also use this descriptor bridge. A supported cast
with positive static valid extents may coexist with runtime-valid operations
elsewhere in the function. Before each cast, lowering restores the original
logical operands' valid state and, where a shared allocation handle is dynamic,
constructs zero-offset static windows for its input and output. Output metadata
is established before those windows and the cast. No metadata state is cached
across branches or loop visits. This also preserves old full-valid aliases after
another alias narrows the allocation. The existing dtype, rounding, geometry
and disjointness requirements remain in force. Runtime-valid or empty casts,
casts of sliced windows, and dynamic contexts containing other restricted
conversion or scratch recipes remain unsupported. Dynamic tail guards only
establish nonempty execution; they do not replace the input's valid-extent bounds.

```text
# loaded = tile.load(x, [0, 0], [16, 64], [16, cols]); doubled = tile.add(loaded, loaded)
buffer.set_validshape(loaded_buffer, (16, cols))
buffer.load(x, (0, 0), (16, cols), loaded_buffer)
buffer.set_validshape(doubled_buffer, (16, cols))
buffer.add(loaded_buffer, loaded_buffer, doubled_buffer)
```

## Matrix storage and cube recipes

Mat, Left, Right and Acc tiles keep their resolved fractal layout in the
`BufferType` (`blayout`, `slayout`, `fractal`, `compact`). Their physical
extents are already whole fractal boxes, and a fractal window has no row-major
byte view, so these spaces never use the `UINT8[N,32]` root. Addressed planners
have already fixed every window, so each distinct window becomes its own
`buffer.alloc` at its final effective address; two descriptors at one address
alias exactly as the planner placed them. PTOAS allocations are addressless and
therefore carry one window each; a same-size relabel of that window becomes a
`buffer.reshape` alias.

```text
# x = a @ b; y = x + a @ b; store y  (FP16 operands, FP32 accumulator)
a_mat = buffer.alloc((), 0)      : Buffer[[64,64], FP16, Mat, NZ]
b_mat = buffer.alloc((), 8192)   : Buffer[[64,64], FP16, Mat, NZ]
a_l0  = buffer.alloc((), 0)      : Buffer[[64,64], FP16, Left]
b_l0  = buffer.alloc((), 0)      : Buffer[[64,64], FP16, Right, ZN]
acc   = buffer.alloc((), 0)      : Buffer[[64,64], FP32, Acc, fractal=1024]
buffer.load(A, (0,0), (64,64), a_mat)
buffer.load(B, (0,0), (64,64), b_mat)
buffer.copy(a_mat, a_l0)
buffer.copy(b_mat, b_l0)
buffer.matmul(a_l0, b_l0, acc)
buffer.matmul_acc(a_l0, b_l0, acc)
buffer.store(acc, (0,0), (64,64), Out)
```

`tile.move` from Mat becomes `buffer.copy`, `tile.extract` becomes
`buffer.extract`, and `tile.matmul` becomes `buffer.matmul`. `tile.matmul_acc`
must already accumulate in place (its accumulator and result share storage) and
becomes `buffer.matmul_acc`. Its optional `init_cond` selects the write form: a
literal chooses one call, and a runtime predicate becomes an explicit `if`
whose arms are `buffer.matmul` and `buffer.matmul_acc`. An accumulator whose
valid rectangle is wider than the product is written through a product-shaped
view of the same storage (another addressed allocation, or a PTOAS
`buffer.reshape`), because PTOAS requires a native matmul destination to match
the product. This is the same native write as the legacy emitter; whole
fractal boxes outside the product keep their data, the rest of a partially
covered box does not. `tile.transpose_view`
needs no call: storage indexing has already declared the relabelled window.
Acc stores drain through the fix-pipe with its unscaled conversions only;
`pre_quant`/`pre_relu`, atomic variants outside the FP32 Acc recipe, phased stores, and cache-policy loads still
fail explicitly until their transfer recipes exist.

Pipeline-stage membership attributes only constrain storage planning, which the
MemRefs already record. The pass drops that attribute (address planning strips
it earlier; PTOAS keeps it until here). Any other call attribute still needs an
explicit conversion contract.

## Branches

Storage legalization has already selected one destination window for each Tile
branch result and placed all required transfers in the arms. Final conversion
removes those Tile results and yield operands. It preserves scalar results in
their original relative order, so native `scf.if` carries only real scalar SSA.

```text
# Input: (chosen_tile, selected_offset) = if flag:
#          then yield (product, 16); else yield (input_tile, 0)
# Storage legalization gives chosen_tile a canonical destination.
selected_offset = if flag:
    buffer.mul(a_buf, b_buf, destination)
    yield 16
else:
    buffer.copy(a_buf, destination)
    yield 0
buffer.store(destination, (selected_offset, 0), (16, 32), Out)
```

A branch result that aliases GM is removed when both arms resolve to the same
existing parameter. The result's later uses then name that parameter directly.
Different GM aliases require a separate dynamic-GM recipe and are diagnosed.
Distributed-tensor branch results are explicitly rejected at this boundary, even
when both arms alias the same parameter; they need a separate conversion recipe.
Nested branches use scoped yield contexts; conversion adds no allocation or
copy to repair a region. Branch and yield source comments are preserved.

## Loops

For and While conversion removes Tile initializers, iter_args, results and
backedge yields after verifying that they name the same legalized storage.
Entry copies already run before the loop, so zero iterations preserve the
initial value. Swap and fanout snapshots are ordinary Buffer writes in the
body; final conversion creates no scratch or copy.

Only scalar iter_args remain in native control flow, in their original relative
order. While conditions use the rewritten scalar bindings. GM carries disappear
when their initial value and backedge resolve to the same parameter; a changing
GM selection requires a separate recipe and is diagnosed. Nested loops and
branches use distinct yield contexts, and each initializer is traversed only
at its binding to avoid repeated walks through enclosing carry chains.
Distributed Tensor loop carries are rejected explicitly at this boundary, as
with branch results, until their region-result and device ABI recipe is supported.
Binary round trips restore While carry definitions before decoding their
condition, preserving shared references from both the condition and body.

```text
# Tile carries (left, row, right, column) become two scalar carries.
(row_result, column_result) = for i in range(count), (row=0, column=0):
    buffer.copy(right_buf, scratch_right)
    buffer.copy(left_buf, scratch_left)
    buffer.copy(scratch_right, left_buf)
    buffer.copy(scratch_left, right_buf)
    yield (row + 1, column + 2)
buffer.store(left_buf, (row_result, column_result), (16, 32), Out)
```

The scalar SPMD queries `tile.get_block_idx`, `tile.get_block_num`, and
`tile.get_subblock_idx` become corresponding internal `buffer.*` queries with
an INDEX value result and no memory effects. Native emission reads the existing
runtime-supplied kernel ABI parameters. These queries remain direct SSA
assignments; `FlattenCallExpr` handles nested source expressions beforehand.

## Initial supported recipes

The current recipes support straight-line kernels, branches and loops with
rank-2 dense Vec FP16/BF16/FP32/INT32 tiles with explicit storage views, use-site windows, static or runtime valid extents, ordinary packed ND GM tensors,
and default load/store policies, plus the cube path above: Mat loads, Mat to
Left/Right copies and extracts, matmul/matmul_acc and Acc stores. It converts allocation, create, load, store,
move, already legalized aliases, and the [typed elementwise recipes](../ir/05-operators.md#typed-buffer-elementwise-recipes).
GM load/store preserve matching element types without casts. `add`/`mul` support
FP16/FP32/INT32; BF16 transfer support does not imply arithmetic support.
Scalar recipe inputs are converted explicitly to the destination dtype before
Buffer calls are constructed; fill shape/dtype select the destination descriptor.

Helper calls, alternate layouts, and
other operation recipes are added in subsequent migration slices. Explicit
low-level conversion diagnoses unsupported forms. The normal pipeline applies the narrower whole-kernel selection described above.

Binary serialization preserves the explicit representation and function stage.
The current Python diagnostic printer is not a Buffer DSL parser round trip.

## Uniform explicit slots

The normal pipeline and explicit lowering API accept qualified uniform slot families. It uses
one `buffer.alloc_multi` and use-site `buffer.slot` aliases, retaining the original
selection expression rather than allocating each selected slot independently:

```text
# Planned Tile member: base=B, size=S, slot_count=3,
# byte_offset=B + (i % 3)*S, slot_index=i % 3
ring = buffer.alloc_multi((), B) : MultiBuffer[Buffer[[1,32], FP32, Vec], 3]
for i in range(K):
    current = buffer.slot(ring, i % 3)
    buffer.load(input, (i,0), (1,32), current)
```

Every member must have the same whole-slot descriptor and static valid extents.
The original allocation capacity must equal count times the descriptor's physical
bytes, and the existing fixed-slot-base proof must recover one shared base from
every member. Native alignment must not introduce a different stride. Partial
write views, mixed descriptors, unresolved offsets and slot loop carries remain
unavailable. Selections are emitted at their lexical uses, preserving enclosing
coordinates and branch guards; they are not hoisted above the loop.

Normal whole-kernel selection additionally requires at most 16 slots in
Vec/Mat/Acc and the existing canonical nonnegative slot-index proof, with one
selector per family throughout an outermost loop. It checks capacity and the
unplaced slot geometry before storage rewriting; lowering rechecks final
placement. Other slot forms retain Tile IR. Native slot emission and autosync
admission have additional independent contracts; successful Buffer conversion
does not imply an executable sync plan.

### Canonical slots after scalar simplification

A slot index may simplify from `i % 2` to `i` inside `for i in range(2)`.
The shared slot qualifier accepts this direct induction variable only in its
original sequential loop, after resolving a bounded chain of INDEX aliases.
It requires literal INDEX bounds and step, `0 <= start <= stop <= slot_count`,
a positive step, and a representable original increment after the last visit.
Unknown bounds, narrowing casts and an unrelated or out-of-scope variable do
not acquire this proof.

The resulting canonical `i % slot_count` belongs to that slot destination.
LowerTileToBuffer and Tile/Buffer code generation consume the same qualified
expression; native output uses the existing unsigned-remainder path. Other uses
of `i`, including GM coordinates and selections in different slot-count families,
are unchanged. This is not a global scalar rewrite. Definition reuse respects
lexical dominance, so sibling branches and reset loop invocations cannot reuse
an unavailable selector. No runtime visits are unfolded.

For native compilation, use `--pto-level=level3` when PyPTO has already placed
buffers and PTO contains explicit addresses. Use `--pto-level=level2` for
addressless output whose memory placement is delegated to PTOAS. This level
choice is independent of synchronization ownership; delegated synchronization
may still be enabled for level-3 input, and explicit owned flags retain their
existing skip behavior. Do not ask level 2 to place an already addressed plan.

`test_slot_index_normalization.py` covers boundaries, zero visits, aliases,
width/overflow refusals, distinct slot counts, branch scopes and resets. It also
checks original GM coordinates through normal Buffer lowering and native C++
generation. The original small Shenggan source and all command/physical checks
are retained; its native driver now explicitly selects level 3 for the newly
reachable addressed output.

## Tests

`tests/ut/ir/transforms/test_lower_tile_to_buffer.py` exercises the public
frontend through the full pipeline for all three planners, checks explicit
allocations and destination writes, verifies immutable/idempotent conversion
and binary persistence, and compiles the resulting PTO with native PTOAS.

`tests/ut/ir/transforms/test_lower_buffer_views.py` checks authoritative capacity,
nonzero window offsets, repeated view identity, fail-closed placement diagnostics,
binary persistence and native compilation on both targets with all three planners.
It also lowers static and runtime slices, an assemble, and runtime valid extents
from `tile.load` and `tile.set_validshape`, including the fail-closed partial
overlap of a runtime window under the addressed planners.

`tests/ut/ir/transforms/test_lower_buffer_matrix.py` lowers explicit and
auto-tiled cube kernels for FP16, BF16, FP32 and INT8 operands, the three
`init_cond` forms and a transposed operand for all planners, then compiles the
PTO natively on both targets.

For numerical system tests, declare pure workload cases with
`st.case(kernel, inputs=..., golden=...)` on the public `@pl.jit` entry (using
named `inputs={"a": ...}` dicts of zero-allocation `st.randn` / `st.zeros`
descriptors or `inputs=lambda: {"a": ...}`) and
configure compile options with
`@pytest.mark.compile(enable_buffer_ir=True, memory_planner=...)` on the test
function, class, or `pytest.param(..., marks=...)` entry (`enable_buffer_ir`
defaults to `True`). The harness applies the marker inside both inline and
precompile-worker compilations; an outer test-thread `PassContext` alone does not
configure worker threads. Enabled cases have distinct cache keys. The harness checks
that selected device functions reach Buffer stage and saves the transformed program
as `buffer_ir.msgpack` beside the native artifacts.

`tests/st/runtime/ops/test_buffer_ir.py` provides load/add/mul/store numerical
cases with orchestration for all three planners, and exact cube cases:
matmul followed by matmul_acc for FP16/BF16/INT8, a K loop with a runtime
`init_cond`, an auto-tiled BF16 matmul and a `b_trans` matmul. Window and
valid-extent cases cover a column slice assembled into a new tile, a runtime row
slice, and runtime valid columns from `tile.load` and `tile.set_validshape`,
each over four runtime values per artifact. Run only this targeted file:

```bash
source .claude/skills/testing/load-env.sh
python -m pytest tests/st/runtime/ops/test_buffer_ir.py --platform=a2a3 --device=0 \
    --precompile-workers "$PYPTO_TEST_JOBS" --save-kernels -v
```

The precompile mode also checks the saved Buffer program and PTO source from the
executed artifact. `--codegen-only` is useful for compilation checks but does not
provide numerical evidence. Harness tests cover inline and pool-thread option
propagation without requiring a device.

`tests/st/runtime/control_flow/test_buffer_ir.py` adds branch, For, While,
nested-loop and fanout numerical cases for each planner. Each compiled device
kernel receives counts and flags read from an orchestration config tensor, so
one artifact exercises multiple runtime paths. For and While cover counts
0, 1, 2 and 3, both branch arms, odd/even swaps, interleaved scalar offsets and
same-GM carries. Separate output bands retain unwritten sentinel values and
the original input after the loop. An asymmetric final expression detects
swaps that a commutative sum would hide. Nested cases include zero outer or
inner iterations; fanout checks two destinations reading one source.

On hosts with the task-submit device queue, run this bounded matrix with:

```bash
source .claude/skills/testing/load-env.sh
python -m pytest tests/st/runtime/control_flow/test_buffer_ir.py --platform=a2a3 \
    --precompile-workers "$PYPTO_TEST_JOBS" --execute-via-task-submit \
    --execute-batch-size=4 --task-max-time=120 --save-kernels -v
```

The queue chooses an available device. On other hosts, omit the queue options
and select an available device with `--device`. The saved-artifact checks also
require scalar-only native loop results and the expected explicit operations;
native compilation alone does not establish numerical correctness.

## Compare gather and ordered results

A2/A3 default selection supports `tile.gather_compare` with full-valid dense
FP16/FP32 sources (EQ or GT) or INT32 sources (EQ). Physical rows contain a
whole number of 256-byte comparison repeats. Indices and counts are INT32;
the index destination has room for every source column. Runtime/empty valid
state, window operands, other comparison modes and A5 retain Tile IR.

Each tuple result must have one direct projection in the producer's sequence.
Both output lifetimes begin at the call, including unread results. Lowering
removes the tuple and emits both ordered destination handles explicitly; it
never recovers outputs or allocates scratch in the Buffer emitter.

The A2/A3 native workspace contains a mask, an INT32 index table and converted
thresholds. For source `[R,C]` with element width `E`, mask row width is
`M = ceil(C / 256) * 32` bytes and the required capacity is
`round_up(R * (M + 4*C + E), M)`. Tensor lowering allocates this full capacity
before planning. Explicit Tile scratch must be full-valid dense UINT8
`[1,bytes]` with at least that capacity and a width divisible by `M`.
Undersized scratch is diagnosed instead of letting native code write beyond it.

Buffer IR keeps the entire workspace as a write-effect operand and gives native
TGATHER a `[R,M]` mask view of its byte-zero prefix. The mask and backing must
share their origin. Source, backing and both destinations must be disjoint.
Only the matched index prefix and the logical count entries are defined; the
remaining index entries and count padding are unspecified.

For the PTOAS planner, `InitMemRef` gives aliased or otherwise shared gather
scratch a private allocation before storage planning. Workspace operands carry
no caller-readable result, so no copy is needed. Private `tile.create` scratch
used only by gather calls retains its allocation. This applies to both Tile
fallback and Buffer selection and preserves other native window parents.

### Contiguous reduction-vector views

The Buffer selector admits a full-valid FP32 reduction column `[L, 1]` in
column-major layout and its row-major `[1, L]` reshape when `L` is a positive
multiple of eight. Both descriptors denote the same contiguous bytes. A shared
backend predicate qualifies this form for selection and `buffer.reshape`
validation; it does not equate an ordinary padded row-major `[L, 1]` tile with a
contiguous column.

The existing storage owner preserves the allocation, byte offset and typed
views. Fixed-address lowering emits aliases at the same planned address;
addressless lowering uses the existing `buffer.reshape` / PTO `treshape` path.
Neither changes payload order or inserts a data movement. Initial admission
requires complete static valid extents and qualified original pitch/provenance;
slice windows, dynamic/partial valid extents, dtype changes and overflowing
physical extents remain outside this added capability.

`test_contiguous_vector_views.py` checks both directions, rejected descriptors,
and a reduction/view/elementwise/inverse-view/broadcast pipeline through all
three planners, with independent host values, modeled access checks and PTOAS
C++ generation. These checks qualify the declared contiguous storage model;
they do not establish native device correctness or add unsupported broadcast
operation recipes.

### Native integer fields on A2/A3

Binary column broadcasts select their native loop from the destination tile descriptor.
In normal mode, one vector instruction repeats across the active rows. Its repeat count
fits in 8 bits, and moving between rows requires each matrix row stride to fit in
255 blocks of 32 bytes. A destination with multiple physical rows and a partial or
runtime valid-column template uses count mode, which advances the row pointers explicitly.
For example, a full-valid static FP32 `[2,2048]` Buffer destination needs a stride of
256 blocks. Buffer selection can keep this kernel in Functional IR, where the emitted
destination has runtime validity and uses count mode.

Both Functional and Buffer code generation check the row and column starts passed to
`TEXTRACT`. Each must fit in an unsigned 16-bit field. For a dynamic start, the full
window's in-bounds contract can establish the limit. For example, a 32-column window
in a 65,552-column source can start at most at 65,520. A 16-column window in the same
source can start at 65,536 and requires additional evidence about its start.
Vec-to-Vec extracts also pass the destination’s active row and column counts through
unsigned 16-bit fields. The same width limit applies to those counts.

### Runtime rows in column broadcast

The FP32 `col_expand_mul` recipe additionally accepts runtime active rows while
retaining a fixed positive full-column extent and a full-valid `[1,N]` carrier.
Physical shape, stride, alias restrictions and native repeat/stride bounds remain
part of the same shared recipe. Runtime `0 <= rows <= physical_rows` is the
existing valid-metadata input precondition; a storage enclosure does not prove
program memory validity. Runtime or zero reduction columns are not admitted.

Lowering restores each operand's current logical valid metadata, sets the output
state and guards the native call with `rows > 0`. A zero-row broadcast updates
metadata without issuing that native operation; unrelated active payloads, such
as the carrier load, retain their original control. Numerical facts concern atomic
integer SSA values and constants under their original comparisons; unchecked
arithmetic substitutions do not establish bounds or positivity. Rows are
compared as actual SSA expressions, not as equal `-1` descriptor fields. The shared
`BufferRuntimeValidAnalysis` checks matching source/output rows, full matrix
columns, the carrier's `[1,N]` state and positive-row control at the use site.
It runs in Buffer verification, which codegen also consumes, so an explicit
Buffer call does not bypass those obligations. Unknown metadata after joins or
backedges is unavailable until re-established. The initial proof owns ordinary
`buffer.alloc` metadata; aliases, slots and borrowed metadata require separate
ownership evidence. No private branch-history state is introduced.

The state scan uses indexed handle facts and constant-time epoch invalidation
at control boundaries, rather than rescanning all handles. It never unfolds
iteration counts; expression equality and guard proof work is charged separately
to the existing arithmetic analyzer. The selected native `5487a6b0`
`TColExpandBinaryCountMode` sets a column-count mask, loops active rows and
restores the vector mask. Like the existing NormalMode, it uses explicit inputs
and output without hidden scratch or numbered events. This newly qualified
variant remains A2/A3-only. A5 and other native implementations require their
own qualification.

Exact dynamic-storage selectors remain unavailable. The explicit conservative
policy can use its sound full-allocation/memory-space effects and existing
closed prefix protocol. Its order-coverage guarantee does not become a
minimum-demand claim. Host tests independently interpret runtime metadata and
active physical rectangles, check output sentinels, token/flag order, matching
and causal reuse; device qualification is separate.

### Matched runtime reductions, valid-axis maps and casts

The same metadata evidence also qualifies FP32 row sum/max and column-carrier
row expansion with runtime rows and fixed positive full columns. Native use
requires actual matching source/output rows and a matching `[rows,1]` carrier;
a full carrier is not silently narrowed to a partial matrix. Native encoding
bounds and declared reduction/row-expansion scratch effects remain explicit.

Whole-capacity contiguous FP32 column `[M,1]` and row `[1,M]` interpretations
preserve original valid prefixes `[r,1]` and `[1,r]` using separately owned native
metadata objects at the same proved placed address. Each data use restores its
own logical state. Dynamic addressless interpretations, dynamic column DMA
variants and unqualified dynamic-column elementwise operations remain unavailable.
Use a qualified row-major axis interpretation for the supported arithmetic.

Direct BF16/FP32 runtime-row casts reuse the shared physical geometry and
use-site metadata service: physical `[M,C]` shapes match, full positive columns
are divisible by sixteen and satisfy native stride/offset fields, and actual
valid rows agree under a positive guard. Existing rounding, saturation and
source/destination disjointness rules are unchanged. A2/A3 source qualification
is separate from native/device execution. See the
[single-core AutoSync architecture](../ir/53-local-autosync-architecture.md) and its
receipt for bounds, independent checks and remaining mixed-valid-domain refusals.
