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

The capacity check uses the target's budgets for the affected memory spaces.
Nested serial bodies contribute events to their function's allocation domain.
Known trip counts weight work. Shared copies are emitted at their original
placement once per execution of that body. The pass keeps control-flow
conditions, carried values, and yields in place. Existing FIFO allocation and
protocol decisions remain with mixed-kernel lowering. A proved shared FIFO
reservation accounts for its automatic Cube-to-Vec receipts.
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

On A5, an unsplit flat Vec push can skip repacking when its single 32-byte-wide
panel has the same byte order as the Mat receipt. The Vec payload comes from
a full pad or a fresh, full rank-two ND load with aligned addressing and
independently proved GM coverage. Mixed-kernel expansion rechecks the current
payload and the transport geometry before lowering the selected move.

An unchanged native Ascend cast can supply its destination footprint and its
scratch requirement without a layout choice. A separate valid-data proof is
required before an alternative can read that result.
Ordinary Mat-to-Left/Right extracts and in-place matrix accumulations can also
prove zero additional workspace. Accumulation keeps its original Acc backing.
For an unsplit Vec-to-Mat transfer captured by a fixed extract in a nested
loop, the pass can change the Vec input layout when the borrowed Mat result,
FIFO slot size, and read and release behavior are all preserved.
An unchanged rank-one A5 load can provide the footprint of its dense Vec
destination. A full flat reshape of such a vector or a fresh cast result can
feed a native column broadcast through the same allocation.

A rewrite requires legal operand bindings, known affected storage, a feasible
assignment, and a verified replacement IR. The pass retains the ordinary
program if any of those checks fail or if the backend exposes no applicable
choice. Tile and Buffer IR selection still follows the active planner and
backend support.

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
