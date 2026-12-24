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

On A5, binary add, subtract, and multiply can write NZ directly from
initialized dense Vec inputs. Matrix inputs use `(i, j)`. A `[1, N]` operand uses `(0, j)` and is
loaded once per column chunk. A dense DN `[M, 1]` coefficient uses `(i, 0)`
and a broadcast load once per row and chunk. The coefficient form applies
to explicit `row_expand_mul`, `row_expand_sub`, and two-operand
`row_expand_add` with a scalar carrier. Packed carriers and calls with
explicit workspace retain ordinary execution. The register instruction
receives operands in their original order. A partial chunk gathers valid
lanes and writes only the occupied panels.

The same writer supports audited forms of `abs`, `neg`, `adds`, `muls`,
`subs`, and default FP16/FP32 `exp`. The `neg` writer multiplies by a
typed −1, matching native TNEG. Supported floating-point `subs` negates
the scalar and then adds it. Scalar operands retain their exact types.
The writer embeds literals and passes supported runtime scalars through
the VF signature. An implicit narrowing or an unsupported capture stays
on the ordinary path. Default `exp` binds its masked `vexp` to the
original call and rechecks the call's type and attributes on substitution.

With the PyPTO Tile planner, independent InCore kernels in a single program
can each use an addressed vector function. Each generated helper belongs to
its caller's compilation unit. The pass conservatively excludes members of
pre-existing groups and both endpoints of explicit peer imports from this
optimization. Mixed lowering can still split an eligible kernel into an AIC/AIV
pair. The Buffer IR and planner requirements remain in force.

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

In a program with independent kernels, a fixed operation with unknown scratch
or a missing FIFO reservation bound can prevent changes in its own allocation
domain. AutoLayout pins the original choices and excludes inserted copies in
that domain before checking the remaining domains. It preserves these restrictions
on retry. If the compiler cannot prove independence, the full capacity check
still applies. A large ordinary allocation alone does not cause pinning since
a different choice may reduce the required memory.

An unchanged A5 Vec-to-Left/Right move can have a known private Vec
pack even when its payload lacks initialization proof. For an unsplit
move with proved ordinary geometry, the capacity model charges the pack
once at the retained move. The Mat FIFO receipt remains borrowed with
unknown local backing. A Vec-only change can proceed when the charged
workspace fits. A change affecting Mat still needs a bound for the
receipt, and the unproved payload remains ineligible for new readers.

For a plain A5 NZ pitch, the default analytical model counts
`rows × (panels − stores_per_row)` additional panel addresses. A native
TMOV repack and a same-width direct writer issue up to eight panels per
store. A full 64-lane FP32-to-FP16 write issues four panels. The model
counts the actual stores, including a bounded tail. `RowPlusOne` has a
zero address proxy and adds a 32-byte row per panel to Vec capacity.
The model also counts each retained and direct path's loads, predicates,
arithmetic, and any required lane packing separately. The unsplit FIFO
price charges payload blocks and bursts, with a zero default charge for
skipped source-gap blocks. The estimates rank implementations without
predicting hardware latency.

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

For a conversion after a typed view, all producers of the same layout must
agree on the view's exact tile type. The backend must offer a conversion
from that type. Materialization checks the emitted operand again. An
independent test backend exercises this contract with a DN-to-ND copy.
The A5 backend does not offer that copy.

On A5, an unsplit flat Vec push can skip repacking when its single 32-byte-wide
panel has the same byte order as the Mat receipt. The Vec payload comes from
a full pad or a fresh, full rank-two ND load with aligned addressing and
independently proved GM coverage. Mixed-kernel expansion rechecks the current
payload and the transport geometry before lowering the selected move. The
backend supplies the transport hint in a typed template of the original move.
Binding requires the original SSA source and preserves the move's other
attributes and destination type.

On A5, a checked native FP16/FP32 cast can define its valid result with
the authored rounding and saturation. Eligible dense casts can write NZ
directly with 64 logical lanes per full chunk. Widening preserves the native
conversion that ignores rounding and saturation. Narrowing requires matching
round-to-nearest-even, round-to-nearest with ties away from zero, or truncation
toward zero, with effective saturation off. Saturation-on narrowing retains the native call because its overflow,
infinity, and NaN results differ from the saturating register instruction.
The original binding preserves whether attributes were absent or explicit.
Source addressing and gather indices use the input element width. Stores use
the output panel geometry, and full loads require aligned, independently
bounded input rows. Unsupported layouts and calls with explicit scratch
retain ordinary execution. Readers can share a repack when the retained
result is independently proved readable and the conversion is legal.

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
reports a capacity overflow, the pass looks for a single changed storage
owner in that memory space. A matching function name restricts the search to
its allocation domain. If mixed lowering renamed the function and its name
no longer matches, the owner must be unique across all domains. The solver
may retry once using the remaining evaluation budget, excluding that operation
choice or shared conversion. The allocator checks the new candidate again.
An ambiguous owner, an exhausted budget,
or a retry that cannot produce a verified, physically feasible change leaves
the ordinary IR in place. Other lowering errors propagate. The preflight emits no pass
callbacks, dumps, reports, or diagnostics. Calling `passes.auto_layout()` as a
standalone pass runs only layout selection and materialization.

## Design principles

### The optimization problem

1. **Keep the solver independent of the compiler and the hardware.** Express new layout opportunities
   by changing how we construct the instance. The solver should never need to know what an add, a
   transpose, a loop or an Ascend FIFO is.

2. **Give the optimizer only the information it uses.** For each implementation, supply the required
   layout of each ordered input occurrence, any direct-input constraint, the output layout and one
   weighted cost. Keep repeated operands distinct. Keep IR calls, lowering details and storage proofs
   alongside the instance for validation and emission.

3. **Let choices compose.** A producer offers layouts it can write. Each consumer specifies layouts
   it can read. A conversion bridges a mismatch. Model Vec → Cube and Cube → Vec handoffs as operations
   with legal endpoint layouts. The solver discovers the combination without a separate route selector.
   Reuse indexing, movement and binding code where contracts agree. A specialized implementation
   must identify the requirement that differs.

4. **Distinguish a logical operation from a physical conversion.** A transpose swaps logical indices
   even when a view implements it for free. A repack changes the physical representation of the same
   logical tensor. A fused layout change belongs to the implementation that performs it.

### Operator and backend design

5. **Group operators by how they access tensors.** Add, subtract and multiply share pointwise indexing.
   Input projections distinguish a matrix from a broadcast row. Preserve operand order, arithmetic,
   rounding, saturation and MX scale semantics independently of the layout choice.

6. **Give each fact one owner.** The IR registry describes semantics and effects. The backend describes
   executable implementations, conversions and their prices. Analysis establishes where they are legal.
   Lowering owns the constraints on which functions can execute together and which helpers they can
   call. The materializer emits the selected implementation. Reuse existing interfaces first.

7. **Generalize from hardware capabilities.** Use dtype, dimensions, alignment and pitch as parameters.
   Every restriction should trace to a semantic requirement, instruction limit, lowering limitation or
   missing safety proof. A benchmark shape or model name is never a legality rule.

8. **Keep legality separate from profitability.** Admit an alternative only when the compiler can emit
   it correctly. Compare legal, priced alternatives globally.
   A missing cost prevents comparison. It never signifies zero. A fast measurement cannot establish
   legality.

### Cost, storage and verification

9. **Price the work that changes.** Use analytical formulas for the actual lowering and calibrate
   hardware coefficients. Count a private pack in its operator, a shared conversion once per execution
   at its legal placement, and every transfer separately. Apply execution frequency once. Omit common
   work from the comparison only when it is invariant across choices.

10. **Prove only what the change requires.** An unchanged operator can guarantee its valid result
    without exposing an instruction-by-instruction trace. A new reader must prove its own access bounds.
    A shared copy also needs the same tensor version and execution conditions through its last use.
    Respect nested regions, loop-carried tensors and branch boundaries.

11. **Treat physical memory as a feasibility constraint.** Track allocation owners, lifetimes,
    padding, scratch and reservations. A zero-copy view can extend a lifetime. Two equal-sized buffers
    can have different owners. Check the selected layout against the physical allocator.

12. **Preserve the ordinary program.** Pin unsupported inputs and outputs while optimizing independent
    neighbors. Limit fallback to the scope of the missing proof. Keep independent allocation domains
    eligible. If no safe change remains, retain ordinary execution. A program that compiles with
    Default should also compile with AutoLayout.

13. **Use examples to test generality.** For each new capability, test a different shape or operator,
    the nearest case that must stay unchanged, and agreement between selection and emitted code.
    Check that adding an independent function preserves the opportunity. Compare against authored
    layouts while preserving unrelated annotations. Verify numerical results on hardware and measure
    latency before claiming a speedup.

### A review example

Suppose two Cube transfers read the same version of a pointwise product. They accept the same NZ
pitch, and a single copy can legally serve both readers. Three representative plans follow.

| Producer output | Additional work | Transfers |
|---|---|---|
| Flat | Two private packs | Two |
| Flat | One shared NZ copy, live through the second reader | Two |
| NZ | No pack | Two |

A fixed reader that requires the original flat backing rules out direct NZ production. A modeled
reader that accepts a converted flat input can still use a direct NZ producer if a legal NZ-to-flat
copy exists. Sharing a single NZ copy across the transfers can win in either case. Adding a reader
should leave the producer description and solver unchanged.

### Review questions

- Which existing variation or invariant justifies this abstraction?
- What must a fixed operator describe or construct? Keep this path as small as its contract permits.
