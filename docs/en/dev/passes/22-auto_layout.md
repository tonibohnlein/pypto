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
protocol decisions remain with mixed-kernel lowering.

For an A5 NZ block write, the default analytical model counts
`rows × (panels − ceil(panels / 8))` additional unstaggered panel addresses
for a plain pitch. This applies to direct vector writers and TMOV repacks.
`RowPlusOne` changes the panel pitch, so its address proxy is zero and its
extra 32-byte row per panel still counts against Vec capacity. A one-panel
store has a zero address proxy for either pitch. The unsplit FIFO price
charges payload blocks and bursts, with a zero default charge for skipped
source-gap blocks. These estimates rank implementations and do not predict
hardware latency.

A backend can also offer an unsplit flat Vec push when one physical panel
has the same byte order as the Mat receipt. The selected move carries a
lowering marker. Mixed-kernel expansion rechecks the current padded payload
and the exact transport before skipping the Vec repack.

A rewrite requires legal operand bindings, known affected storage, a feasible
assignment, and a verified replacement IR. The pass retains the ordinary
program if any of those checks fail or if the backend exposes no applicable
choice. Tile and Buffer IR selection still follows the active planner and
backend support.
