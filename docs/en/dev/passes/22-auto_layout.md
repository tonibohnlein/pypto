# AutoLayout

`AutoLayout` runs after [InferTileMemorySpace](22-infer_tile_memory_space.md)
and before [LowerOrderedColumnBroadcasts](22-infer_tile_memory_space.md#lowerorderedcolumnbroadcasts).
Select it with `ir.OptimizationStrategy.AutoLayout` in `ir.compile` or
`PassManager.get_strategy`. The `Default` strategy omits this pass.

The pass analyzes Tile producers and their ordered uses. The backend describes
legal implementations and conversions, their cycle estimates, and physical
storage requirements. The solver can choose a direct producer or one conversion
shared by multiple readers. For example, a vector function can write an NZ
destination directly, and several Vec-to-Cube moves can reuse one NZ copy when
the producer retains its ordinary layout.

On A5, binary add, subtract, and multiply can write NZ directly from two
initialized dense Vec inputs. The writer uses each operand's index projection.
It loads a matrix on each row and a broadcast operand once per register
chunk. The register instruction receives the operands in their original order.
When a row ends in a partial register chunk, the direct writer gathers the
valid lanes and stores only the occupied panels.

The capacity check uses the target's budgets for the affected memory spaces.
Nested serial bodies contribute events to their function's allocation domain.
Known trip counts weight work. Shared copies are emitted at their original
placement once per execution of that body. The pass keeps control-flow
conditions, carried values, and yields in place. Existing FIFO allocation and
protocol decisions remain with mixed-kernel lowering. The cross-core analysis
provides the fixed reservation and the exact Cube-to-Vec receipts that use it.
Capacity accounts for the reservation once in its allocation domain and memory space.
In a multistage loop, owned allocations may be replicated when the pipeline
is lowered. The pass keeps the ordinary program if it cannot bound that
storage in a memory space affected by a layout choice.

For an A5 NZ block write, the default analytical model counts
`rows × (panels − ceil(panels / 8))` additional unstaggered panel addresses
for a plain pitch. This applies to direct vector writers and TMOV repacks.
`RowPlusOne` changes the panel pitch, so its address proxy is zero and its
extra 32-byte row per panel still counts against Vec capacity. A one-panel
store has a zero address proxy for either pitch. The unsplit FIFO price
charges payload blocks and bursts, with a zero default charge for skipped
source-gap blocks. These estimates rank implementations and do not predict
hardware latency.

A shared flat-to-NZ conversion uses the native A5 TMOV when every load stays
within the initialized tile. The native tail predicates its store while
loading a full register. For a short row with an addressed vector function
available, the shared conversion uses the bounded register writer and gathers
only active lanes in the final chunk. One allocation for the selected pitch
serves all eligible readers through their last use.

On A5, a full rank-two Vec transpose can use `tile.transpose_view` when the
selected input uses canonical dense ND or DN addressing and every use accepts
the dual layout. The typed view swaps the dimensions, keeps the source
allocation live through all of its readers, and needs no result or scratch
allocation. The pass compares it to the ordinary TTRANS gather or scatter
cost. Authored scratch, split execution, and incompatible readers can keep
the original physical transpose.

On A5, an unsplit flat Vec push can skip repacking when its single 32-byte-wide
panel has the same byte order as the Mat receipt. The Vec payload comes from
a full pad or a fresh, full rank-two ND load with aligned addressing and
independently proved GM coverage. Mixed-kernel expansion rechecks the current
payload and the transport geometry before lowering the selected move. The
backend supplies the transport hint in a typed template of the original move.
Binding requires the original SSA source and preserves the move's other
attributes and destination type.

On A5, a checked native cast between FP16 and FP32 can define its valid
result with the authored rounding and saturation. The pass tracks the
destination footprint and scratch independently of that proof. Every added
reader still needs bounded accesses to the current storage version.
Ordinary Mat-to-Left/Right extracts and in-place matrix accumulations can also
prove zero additional workspace. Accumulation keeps its original Acc backing.
For an unsplit Vec-to-Mat transfer captured by a fixed extract in a nested
loop, the pass can change the Vec input layout when the borrowed Mat result,
FIFO slot size, and read and release behavior are all preserved. The target
identifies the original borrowed result by its SSA backing.
An unchanged rank-one A5 load can provide the footprint of its dense Vec
destination. A full flat reshape of such a vector or a fresh cast result can
feed a native column broadcast through the same allocation.

A rewrite requires legal operand bindings, known affected storage, a feasible
assignment, and a verified replacement IR. The instance builder checks each
replacement binding before weighting its cycle estimate. A site needs one
unambiguous ordinary recipe with a known price to participate in selection.
The pass retains ordinary execution for a site with missing or ambiguous
ordinary evidence. Tile and Buffer IR selection still follows the active
planner and backend support.

In the Ascend pipeline with the PyPTO memory planner, each changed candidate
also runs through the production lowering and physical address allocator before
`AutoLayout` publishes it. This checks the actual footprint after lowering,
including reuse slots, alignment, and FIFO reservations. If the allocator
reports that a memory space exceeds its capacity and the plan identifies a
single changed storage owner in that space and allocation domain, the solver
may retry once. It excludes that operation choice or shared conversion and
uses the remaining evaluation budget. An ambiguous owner, an exhausted budget,
or a retry that cannot produce a verified, physically feasible change leaves
the ordinary IR in place. Other lowering errors propagate. The preflight emits no pass
callbacks, dumps, reports, or diagnostics. Calling `passes.auto_layout()` as a
standalone pass runs only layout selection and materialization.
