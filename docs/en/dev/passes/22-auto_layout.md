# AutoLayout

`AutoLayout` runs after [InferTileMemorySpace](22-infer_tile_memory_space.md)
and `NormalizeCubeToVecReceipts`, and before [LowerConfiguredPointwise](22-infer_tile_memory_space.md#lowerconfiguredpointwise).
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
receives operands in their original order. The ordinary elementwise binding
provides the native instruction family and register arithmetic for the
registered backend. A matrix-only binding lists verified dtypes and
supports full, equally shaped inputs. A row projection also needs a supported
ordinary broadcast binding. A partial chunk gathers valid lanes and writes
only the occupied panels. An overridden backend op uses the capability
supplied with its own binding.

On A5, `tile.maximum` and `tile.minimum` can write either NZ pitch through
the same pointwise writer for two full, equally shaped FP16 matrices with
initialized dense Vec storage. Repeated inputs still occupy two ordered
argument slots. The registered VMAX and VMIN instructions implement the
operations emitted as TMAX and TMIN on the ordinary Tile path. Broadcast,
partial validity and other dtypes retain the ordinary binding.

The pointwise declaration records the data projection for each ordered argument.
Shape-only operands supply the result domain, and scalar and scratch operands
have no data projection. Quantization and dequantization share the logical
row parameter projection. Their coupled parameter types and physical layouts
remain subject to the operator and target contracts. A packed predicate or
unequal partial domains retain their fixed interpretation.

Native result evidence is checked independently of the configured register
writer. Default-precision FP16 and FP32 `log` can establish an ordinary
result for a downstream reader. A configured writer needs a register
implementation. A new read of borrowed storage needs its own bounds proof.

AutoLayout binds the exact plain or padded NZ result on the original logical
call. Ordinary Ascend lowering checks the current operands, backing and each
reader, then emits the addressed vector helper. The same path lowers a
supported authored configuration under either strategy. If direct writing is
unavailable, ordinary lowering computes the result in its inferred flat
layout. It can propagate the flat descriptor through aliases and through a
branch result or loop carry when all values at that position agree. Raw
register accesses, unproved tuple fields, and other physical readers retain
their original descriptor. A producer with a registered repair restores the
exact NZ layout once, using a bounded register copy for short rows when
required. Ordinary restoration also covers typed calls outside the direct
writer's domain, such as FP32 extrema and row expansion with packed
coefficients or explicit workspace. An outlined raw VF reader checks the
caller's NZ descriptor against the capture declaration before using its
authored register offsets.
An ND store or a backend operand that requires flat addressing may read
the producer's temporary at its original argument position. The producer
and reader must be in the same execution region, with proof of the same
data and descriptor version. If version analysis skips a region, forwarding
requires an independent immutability proof. An inferred result whose
operands still need layout repair stays with the ordinary layout resolver.
An authored Vec-to-Vec move retains its NZ pitch when its other addressing
fields match the inferred destination. If a branch or loop needs a copy between distinct
A5 NZ allocations with the same descriptor, Ascend copies the valid payload
of each panel using views at the original physical addresses. The views
retain the pitch and leave inter-panel padding untouched.

Type re-deduction carries requested Vec NZ addressing through compatible
rewrites when the backend supplies the authored result binding. This includes
the final hop of an INT32-to-FP32-to-FP16 cast. The
destination's defining assignment retains its allocation binding. For an
unsized single-slot named allocation, ordinary lowering can compute in a
separate flat temporary and restore into the named slot. The allocator sizes
that slot from the unchanged NZ descriptor. A flat consumer can reuse the
temporary only when it reads the current SSA definition of that slot. Explicitly
undersized or incompatible backing is rejected before code generation.

After allocation, a raw register helper that accesses a padded NZ tile must
fit its actual backing. When its offset varies with static register loops, the
compiler checks the full offset range, block alignment and exclusion of the
padding row. A padded FP16 `16 × 128` descriptor uses 4352 bytes. Its last
complete row read with pitch 17 ends at byte 4320.

The same writer supports audited forms of `abs`, `neg`, `adds`, `muls`,
`subs`, and default FP16/FP32 `exp`, `sqrt`, and `relu`. The `neg` writer multiplies by a
typed −1, matching native TNEG. Supported floating-point `subs` negates
the scalar and then adds it. Scalar operands retain their exact types.
The writer embeds literals and passes supported runtime scalars through
the VF signature. An implicit narrowing or an unsupported capture stays
on the ordinary path. The default floating-point unary forms use masked `vexp`,
`vsqrt`, and `vrelu` with zeroing. The ordinary backend checks the call's types
and attributes before substitution. Precision variants require their own
arithmetic contract.

With the PyPTO Tile planner, independent InCore kernels in a single program
can each use an addressed vector function. Each generated helper belongs to
its caller's compilation unit. The pass conservatively excludes members of
pre-existing groups and both endpoints of explicit peer imports from this
optimization. Mixed lowering can still split an eligible kernel into an AIC/AIV
pair. The shared analysis records the device-call, peer, planner and split
facts for the current IR. Ascend checks those facts and prospective Buffer
selection with the same predicate for configured-writer estimates and ordinary lowering.

The capacity check uses the target's budgets for the affected memory spaces.
Nested serial bodies contribute events to their function's allocation domain.
Known trip counts weight work. Shared copies are emitted at their original
placement once per execution of that body. The pass keeps control-flow
conditions, carried values, and yields in place. The target describes reservations
from the complete site inventory of each allocation domain, including fixed and
opaque sites. Capacity counts each reservation once per domain and memory space.
It exempts only the external SSA backings covered by that evidence. After rewriting,
the target confirms the same number of bytes and continued coverage for every live
backing that received this exemption in an affected space. Ascend derives this
evidence from its mixed-kernel pipe rules, including the largest fixed endpoint.
An implicit A5 pipe can have known local scope while its size is still unknown.
In a multistage loop, lowering can replicate owned allocations. An unknown bound
on that storage in an affected space, on scratch, or on a FIFO reservation can
prevent changes in its allocation domain. An author-declared allocation whose
size will be resolved by `InitMemRef` can also keep its domain on the ordinary
path when the backing, space, and slot declarations agree and the members have
statically bounded sizes. The largest member contributes a lower bound once per
backing. With proved independence, AutoLayout
pins the domain's original choices and retains only its exact ordinary copies.
It checks capacity in the remaining domains. It preserves those restrictions on retry.
The check accounts for nested bodies, device calls, groups, peer imports, and
shared backing. A malformed lifetime or an already over-budget ordinary lower
bound prevents unchecked pinning. An affected allocation with ambiguous ownership
or an uncovered borrowed receipt retains its capacity check unless the target
confines the unresolved backing to a proved independent domain and that domain
stays ordinary. An unknown reservation also requires confinement evidence,
even when all visible allocations are owned. The normal allocator still checks the program.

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
available, the typed move uses the bounded register writer and gathers only
active lanes in the final chunk. One allocation serves readers of the same
SSA value and observed version when their source descriptor, target pitch,
and proved placement agree. Each occurrence rechecks version and placement.
The copy stays live from its write through the last reader. Plain and padded
destinations require separate copies when both are requested. Readers across
execution boundaries or after an alias mutation keep private packs or the
ordinary path when no shared placement can be proved.

For a full-row multiply followed by `abs` and two Mat transfers, the declared
plan can use two private packs. The solver can keep the flat `abs` and share a
copy, or write the selected NZ layout directly and pass it to both transfers.
Each plan still carries both FIFO costs and must fit its allocation domain.

On A5, a full rank-two Vec transpose can use `tile.transpose_view` when the
selected input uses canonical dense ND or DN addressing and every use accepts
the dual layout. The typed view swaps the dimensions, keeps the source
allocation live through all of its readers, and needs no result or scratch
allocation. The pass compares it to the ordinary TTRANS gather or scatter
cost. Authored scratch, split execution, and incompatible readers can keep
the original physical transpose.

A conversion can read a changed producer when its eligible implementations
for that layout agree on the exact descriptor, backing contract and readable
coverage. The conversion query sees the authored declaration and the actual
source. A typed view keeps its backing live, and a copy receives a separate
allocation. A borrowed receipt keeps its original backing and requires
explicit readable coverage. An independent test backend exercises reverse
copies from owned NZ results and from typed views. A5 offers proved flat-to-NZ
copies.

On A5, an unsplit flat Vec push can skip repacking when its single 32-byte-wide
panel has the same byte order as the Mat receipt. The Vec payload comes from
a full pad or a fresh, full rank-two ND load with aligned addressing and
independently proved GM coverage. Mixed-kernel expansion rechecks the current
payload and the transport geometry before lowering the selected move. The
backend supplies the transport hint in a typed template of the original move.
Binding requires the original SSA source and preserves the move's other
attributes and destination type. Ascend validates the added hint both when offering
the move and on the rewritten snapshot.
Storage analysis proves when a descriptor-only alias exposes the current
version of an already initialized full pad. Only such an alias inherits
readability. Fresh writers use their own ordinary result evidence.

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

An authored A5 pointwise result can also consume full NZ matrix rows directly.
The checked helper addresses each source by its own panel width and pitch,
independently of the destination. Every read must use the current initialized
version of a fresh, bounded backing. The traversal counts one strided load per
source occurrence and register chunk. FP16-to-FP32 widening uses a 64-lane
predicate to read four source panels. A short final chunk, unsupported
projection or unproved backing stays on a checked ordinary path where
available. If a configured reader cannot lower, its dependent writers return
to ordinary lowering as a group. Both strategies use this same lowering for
the authored layout.

Ordinary Mat-to-Left/Right extracts and in-place matrix accumulations can also
prove zero additional workspace. Accumulation keeps its original Acc backing.
For an unsplit Vec-to-Mat transfer captured by a fixed extract in a nested
loop, the pass can change the Vec input layout when the borrowed Mat result,
FIFO slot size, and read and release behavior are all preserved. The target
identifies the original borrowed result by its SSA backing.

A different descriptor on borrowed storage requires separate evidence for the exact
backing, allocation domain, memory space, reserved and readable extents, protocol,
and release point. The pass checks ownership, placement and all reads against those
bounds. The target validates its protocol and access rules before selection and after
binding the new SSA descriptor. An owned conversion from that result incurs its own
allocation until its final reader. The normal allocator still checks the lowered IR.

An unchanged rank-one A5 load can provide the footprint of its dense Vec
destination. A full flat reshape of such a vector or a fresh cast result can
feed a native column broadcast through the same allocation.

AutoLayout, ordinary Ascend lowering and mixed-kernel expansion use the same
internal analysis of uses, versions and storage for their respective IR
snapshots. The optimizer alone constructs, prices and selects alternatives.

Fixed operations provide ordinary output, valid-result, scratch and receipt
evidence. The instance pins their inputs to the authored layouts and retains
their reads and workspace. A2/A3 GM transfers, proved fixed A5 NZ crossings
and native transposes with no legal view require no priced recipe. A sole
offer is still needed if it carries a variable port or a receipt guarantee
absent from ordinary evidence. Private repacks that vary between choices
remain priced. A fixed producer can feed a changed reader when it guarantees
the valid result and the new reader proves its own access bounds.

Three fixed producer families illustrate how those checks compose.

- A rank-two `tile.load` records the GM handle and window, including source
  layout and strides, offsets, tile and valid extents, cache policy, clamp
  and destination descriptor. The GM handle is separate from Tile input ports.
  The original load must read a current GM version. A retained dynamic window
  can establish validity at its original use without authorizing a new GM read.
- `tile.row_sum`, `tile.row_max` and `tile.row_min` read slot 0 along axis 1.
  Slot 1 is a separate writable scratch Tile. Its allocation stays live
  through the reduction and is counted once. The native A5 binding can publish
  a fully valid column for complete FP16 rows with adequate scratch. Sum also
  has an FP32 proof. A reader such as `tile.row_expand_mul` can change layout
  while the original reduction stays fixed. Other reduction forms record the
  axis, the result type and their actual workspace. In particular, the two
  forms of `tile.col_sum` retain their distinct reduction orders.
- A plain `tile.matmul` reads Left and Right in that order and contracts axes
  1 and 0. Physical and valid contraction extents must agree. The fresh Acc
  result requires both current inputs and a checked native layout. Accumulation
  pins the existing accumulator backing. Bias, MX scale operands and batch
  coordinates have separate roles. Phased, scaled and accumulating calls do
  not inherit the ordinary two-input result guarantee.

Compaction and MX quantization keep their paired outputs and explicit
workspaces together in ordinary lowering. Public axis-zero MX quantization
changes logical orientation. The raw operation retains the source orientation,
and the exponent repack has its own workspace. Layout analysis preserves
unproved result fields and their uses. Sorting preserves key/index records
and input list order. The registry resolves the trailing workspace of a
multiway merge from its actual arity. Call-specific effects support layout
analysis. Software pipelining requires its own established workspace contract.

An A5 load directly from DN GM to Mat uses the native ZN descriptor. Loading
through Vec has a different storage contract. For a full, aligned, dense FP16
DN window, the ordinary PyPTO lowering can load a native DN Vec tile, view its
bytes as the transpose and gather the original logical rows into NZ. This
requires an independent, unsplit kernel and a native NZ input grant from
every Mat reader. One incompatible use rules out the shared pack. The view
shares the staging allocation, and the readers need no private pack. Both
`Default` and `AutoLayout` preserve the Mat shape and layout pins. The solver
has no transposed FIFO alternative for this load.

The coverage probe records access, ordinary storage, readable results, prices
and solver choices separately. Run `tests/benchmarks/auto_layout_coverage.py`
with `--emit` to also run the production pass and lowering suffix on each
distinct snapshot. Emission reports PTO generation for the program. It does
not establish device execution or confirm a diagnostic solver assignment.

A rewrite requires legal operand bindings, known affected storage, a feasible
assignment, and a verified replacement IR. The instance builder checks each
replacement binding before weighting its cycle estimate. The same checker
binds pointwise writers and layout-bearing moves to the original operator,
ordered data occurrences and scalar arguments. It compares the resolved
projections, workspace and effects. Pointwise writers supply the physical
result type. For an owned move, the checker can add missing destination
layout fields authorized by the operator registry. It preserves explicit
layout pins and other call fields, and verifies that ordinary type deduction
produces the proposed descriptor. This configuration requires a fresh owned
result and proved zero scratch. Alternatives that change borrowed backing or
aliasing require their own storage proof.

A5 enumerates executable pointwise input tuples from the addressing modes
supported by its register matcher. A tuple can keep flat operands, change
one distinct matrix source to a supported NZ pitch, or read both matrix
sources at a common NZ pitch. Repeated occurrences of one source request the
same representation and keep their ordered arguments. The result pitch
varies independently. The backend prices each tuple without needing an
upstream offer for that layout.

The instance matches each demand against layouts available from its producer.
A native port needs an exact producer layout. A convertible port can also use
a checked, priced flat-to-NZ copy. A compatible pointwise reader and a Mat
transfer can share a copy of the same live SSA value, even when its original
load is fixed in flat storage. A copy stays live through its last reader
and consumes capacity over that interval. Each transfer has its own cost.
The instance removes choices whose inputs cannot be supplied before search.
Every NZ read needs an agreed descriptor, an exact owned footprint and
current initialization at its original occurrence. Selection checks rebound
operands and their readers again before allocation.

A configured writer
or bounded copy requires both a local binding check and a batch check of the
rebound results and their readers. Ordinary lowering uses the same structural
reader checks. A reader grants access by original call argument position.
Every Tile occurrence needs a unique direct use with a current initialized
version, including when the same Tile appears in several arguments. A5's
checked Vec-to-Cube transfer grants its source argument access. Ordinary
lowering publishes configured storage only after proving its input
versions and write destination. A producer-side restore accounts for its flat
temporary and any ordered broadcast expansion. If a later reader uses the
flat temporary and its lifetime is unavailable to the capacity check, scratch
remains unproved. A site needs one
unambiguous ordinary recipe with a known price to participate in selection.
The pass retains ordinary execution for a site with missing or ambiguous
ordinary evidence. Tile and Buffer IR selection still follows the active
planner and backend support.

A5 pricing counts per-invocation arithmetic, memory instructions, predicates,
loop work, and FIFO bursts with provisional coefficients. Pointwise estimation
uses the work recorded by the checked register traversal and the native
instruction's traversal, including ordered expansion when required. Ordinary
lowering builds the writer from the current IR. Full chunks load a register
and partial configured chunks gather the valid elements. A plain NZ
store also carries a panel address proxy for repeated addresses within that
same store. The native FP32-to-FP16/BF16 narrowing path can set and restore
saturation control bits. The model uses the generic invocation term and gives
those control operations no separate charge. The instance applies
`setup_once + executions × recurring_cycles` at the legal placement. A shared
conversion is charged once per execution of that placement, and each FIFO
transfer is charged separately. Relative execution counts require zero setup.
The coverage probe reports the ordered input descriptors, output descriptor,
native and configured work counts, and unweighted estimates for accepted choices.

An attributable reader rejection can restore all implicated independent
allocation domains to their ordinary choices in a single step. AutoLayout
resolves copies and lifetimes again, retains the capacity checks in those
domains, and validates the rebuilt candidate. The restored choices and
conversion restrictions carry into any physical retry. An unattributable
failure or a second reader rejection returns the ordinary program.

In the Ascend pipeline with the PyPTO memory planner, each changed candidate
also runs through the production lowering and physical address allocator before
`AutoLayout` publishes it. This checks the actual footprint after lowering,
including reuse slots, alignment, and FIFO reservations. A capacity failure names
the lowered function and memory space. The pass uses the original symbol or the
actual calls in its generated Group to identify a unique, independent allocation
domain. If there is a single changed storage owner there, the solver may retry
once using its remaining budget, excluding that choice or shared conversion.

If the retry is unavailable or fails again in a proved independent domain,
AutoLayout restores the ordinary choices of the implicated domains in the first
verified assignment. It resolves copies and lifetimes again, checks the whole
proposal, and runs a final physical preflight. Missing lineage, coupled storage,
or failure on that final preflight returns the original program. A failure in
ordinary allocation still reports the allocator's error. Other lowering errors
propagate. Preflight emits no pass callbacks, dumps, reports, or diagnostics.
Calling `passes.auto_layout()` as a standalone pass runs only layout selection
and materialization.

## Effects and initialized regions

Analysis resolves effects for the original argument occurrences, including fixed
calls, discarded results and tuple-producing operations. Data reads need current
initialized bytes. Descriptor operands keep their SSA dependencies. Scratch
operands need a separate live allocation that can hold the operation's temporary.
The operator's result coverage contract and the target's ordinary implementation
evidence are both required before a fixed writer can support a new reader.

Allocation alone leaves the tile contents unproved. A write changes the storage
version, even if the written rectangle cannot be proved. An initialized patch at
the origin of an otherwise empty flat tile can establish that rectangle. A slice
must fit inside the rectangle to inherit the proof. Descriptor changes and byte
aliases keep the original backing. A tuple field without an explicit allocation
or alias proof stays fixed, and workspace writes are associated with the original
invocation.

## Effectful store input

A checked A5 Vec store into a dense DN GM window supplies a fixed DN input
demand. The source Tile must be fully valid and the static rank-two window,
destination strides, element type and byte alignment must be proved. A store
can cover a subrectangle at an aligned nonzero offset. The binder replaces the
unique Tile read resolved by analysis and retains the original offsets,
destination alias, attributes and write position. Rank changes, atomic updates, scales, partial
tiles, unproved data and unmatched destination handles retain ordinary lowering.

A native DN value satisfies the demand on its existing backing whenever the
store's own alignment and window constraints hold. Only the ND-to-DN repair
requires supported transpose geometry. For a proved owned ND value, Ascend implements the conversion with a physical transpose into
a new allocation and a transpose view that restores the logical axes over that
allocation. The transpose requires an explicit scratch Tile. Capacity counts
the source, scratch and new backing at the transpose, then keeps the backing
through the last shared reader. The estimate uses the native transpose work.
The store itself has the same write and workspace requirements for either
delivery once its input is DN.

The ordinary assignment includes this conversion when needed. Ordinary layout
resolution and AutoLayout use the same typed expansion, and the ordinary
resolver leaves a store with a checked DN input in place. An allocation domain
that falls back can retain the identical ordinary conversion with the same
source, placement and reader occurrences. Its work and storage stay in the
resolved plan, and ordinary layout resolution emits it when that domain stays
unchanged during materialization. When the required conversion has no
comparable estimate, AutoLayout pins its producer to the ordinary configuration
and retains the same reader occurrences in the physical plan. The invariant
copy is outside the cost comparison, but its copy backing, scratch and reader
lifetimes still count toward capacity. Independent choices remain eligible.

## Ordinary Cube to Vec delivery

Both Ascend strategies run `NormalizeCubeToVecReceipts` after memory inference.
For an unsplit A5 kernel with one automatic FP32 Acc-to-Vec receipt, the pass
rebuilds an inferred move with a typed ND result. It requires compiler provenance
from an unannotated DSL assignment, a complete pipe inventory, and direct
readers in the same execution interval. Multiple direct ND stores can share
the ordinary receipt. With one bounded native pointwise reader, normalization
also re-deduces its inferred result descriptor and rechecks the reader on the
rebuilt graph. The pointwise result must own its storage and feed direct ND
stores. The backend proves that the ordinary instruction can read full
registers within the receipt. For matrix maximum, the other operand in
either slot must come from a bounded load whose current payload has disjoint
storage. A matching shape alone does not establish that proof. The same
operand and release checks govern normalization and layout selection. The pass
preserves explicit move layout fields and result descriptors or backings
pinned in the input IR. Aliases, raw accesses and unproved pipe configurations
retain their existing form.

A checked DN GM store can use a native DN receipt directly. For an ND receipt,
the existing transpose and transpose-view expansion can read the borrowed slot
when the backend proves its initialized full FP32 payload from an ordinary FP16
contraction, exact Vec ring coverage, and a single current store use. The
contraction uses the same ordered operand and fresh-result checks as ordinary
lowering. The move's Acc read and the receipt's release are different
occurrences, each proved against its own backing and storage version. The pipe
reservation covers the receipt. The transpose and its scratch each have a
separate owned allocation. Default and AutoLayout use the same repair proof.
When ordinary pointwise lowering can generate a vector helper in the same
kernel, it binds the proved borrowed-input repair first, while the original
pipe inventory is visible. Arbitrary call targets remain opaque to that
inventory check.

AutoLayout prices that repair once when an estimate is available. Its capacity
check always counts the slot ring once, the owned output through its store,
and the scratch at the transpose. The external read proof is scoped to the exact SSA
backing and its final read. When another choice changes the kernel, the pass
revalidates the rebuilt copy and reservation before allocator preflight. The
copy is then the receipt's last reader. A pinned DN receipt with a direct DN
store needs the same ring proof and no owned repair.

For an eligible inferred receipt, AutoLayout can also bind a typed DN move.
The original Acc producer and operand version stay fixed. ND and DN require
the same local ring and deliver the same full FP32 payload. One native Fixpipe
delivery performs either layout conversion, so the analytical estimate
charges one invocation, one contiguous transfer and its payload blocks for
each mode. The backend offers the same endpoints for a direct ND store,
a modeled ND pointwise reader, or a DN store. Each reader contributes its
own demand. A DN store can use the DN receipt directly or request the checked
conversion. A native ND read keeps the ND receipt and uses the native
instruction estimate for its fixed reader work. Configured writers require
owned backing. The borrowed payload proof authorizes that occurrence on the
original backing through the exact release, including when an unrelated choice
rebuilds the kernel. Both initializers must agree on the selected slot geometry
and epilogue. Explicit protocol operations retain their original payload,
address dependencies, reservations and synchronization in ordinary lowering.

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
   Share traversal, tail handling and destination stores across the family. For example, `abs` and
   `neg` can use the same NZ writer while the backend supplies an absolute value instruction for
   one and multiplication by a typed −1 for the other.

6. **Give each fact one owner. Separate layout selection from arithmetic lowering.**
   The IR registry owns operator semantics and effects. The backend describes executable operator
   configurations, layout conversions and their costs. Analysis checks legality at each use.
   AutoLayout selects a configuration, binds the input and output layouts in IR and materializes
   the required layout changes. It can insert, share or remove repacks and realize a transpose
   as a view when that preserves the logical index mapping.

   Ordinary backend lowering owns arithmetic instruction selection, register code generation and
   the rules for which functions can execute together and which helpers they can call.
   For example, AutoLayout can select `add(ND, ND) → NZ`. The backend emits the addition and NZ
   store. The same lowering should be available for an equivalent authored configuration with
   AutoLayout disabled.

   Reuse existing backend interfaces. Keep arithmetic dispatch and operator lists out of AutoLayout.
   Once the backend supports an equivalent, priced implementation that fits an existing family's
   access and storage requirements, it should become a candidate without edits to the pass or solver.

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
- For the same operator and layouts, can ordinary lowering emit the same arithmetic with AutoLayout
  disabled? Which IR changes are needed solely to realize the layout decision?
- If supporting another arithmetic instruction requires changing layout code, which access, storage
  or lowering requirement changed?
- What must a fixed operator describe or construct? Keep this path as small as its contract permits.
