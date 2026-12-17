# AllocateMemoryAddr Pass

Assigns real memory addresses to MemRefs backed by existing allocations.

## Overview

This pass allocates concrete memory addresses for non-DDR MemRefs. The
`tile.alloc` statements declare allocation roots and sizes, so their pointer
results and Call arguments remain unchanged; addressed MemRefs live on tile and
tensor types. The pass also resolves
`system.reserve_buffer(base=AUTO)` before PTO code generation. Address
placement is selected by `MemoryPlanner`:

- `PYPTO` uses the deterministic sequential allocator after `MemoryReuse`.
- `DSA_RP` constructs and solves capacity-constrained dynamic storage
  allocation with reuse penalties in process.
- `PTOAS` skips this pass and leaves address assignment to ptoas.

**Key responsibilities**:

- Collect unique MemRef objects from TileType variables
- Resolve `system.reserve_buffer` bases to explicit addresses per function
- Allocate aligned addresses within each independent memory space
- Under `DSA_RP`, preserve correctness constraints and minimize recognized
  costly reuse among capacity-fitting placements
- Update MemRef addresses in all variable types
- Preserve `tile.alloc` pointer declarations while updating every MemRef use

**When to use**: Final memory-management pass before code generation. Under
`PYPTO` it runs after `MemoryReuse`; under `DSA_RP`, `MemoryReuse` is skipped
and this pass consumes the allocation identities from
`MaterializeSemanticAliases`.

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::AllocateMemoryAddr()` | `passes.allocate_memory_addr()` | Function-level |

**Factory function**:

```cpp
Pass AllocateMemoryAddr();
```

**Python usage**:

```python
from pypto.pypto_core import passes

alloc_pass = passes.allocate_memory_addr()
program_with_addrs = alloc_pass(program)
```

Select the opt-in DSA-RP mode at compilation:

```python
from pypto.ir import compile
from pypto.pypto_core import passes

compile(program, memory_planner=passes.MemoryPlanner.DSA_RP)
```

## Algorithm

1. **Collect MemRefs**: Traverse the function and collect unique allocation
   identities and their views.
2. **Resolve reserve buffers**: Assign explicit bases to AUTO reservations and
   exclude their ranges from ordinary placement.
3. **Select placement**:
   - `PYPTO`: sort MemRefs by name and allocate sequential aligned addresses.
   - `DSA_RP`: build the in-memory problem described below and run canonical
     greedy.
4. **Update in place**: Use `MemRefUpdateMutator` to:
   - Replace old MemRef references in variable types (TileType/TensorType) with new MemRefs containing real addresses
   - Rewrite `system.reserve_buffer` kwargs with the resolved explicit `base`

### DSA-RP policy

Each on-chip memory space is an independent fixed-capacity arena. One
post-alias allocation identity becomes one buffer with byte size, alignment,
and a conservative half-open lifetime. The problem has:

- **hard constraints** for lifetime interference, reserved ranges, semantic
  no-alias rules, target hazards, and requested pipeline-stage separation.
  Author-declared `pl.MemRef` allocations
  are also hard-separated from every other allocation in their memory space.
  A multi-slot declaration is placed as one buffer covering its full declared
  extent, while each member retains its constant or runtime-selected slot offset.
  For operations explicitly registered as supporting functional in-place
  execution, the final input read may share the operation boundary with the
  output write, but the allocations must either share a base address or be
  disjoint. A shared base permits safe unequal-size operations such as
  A5 narrowing casts; staggered overlap remains forbidden. Target-specific
  no-alias rules take precedence: A2/A3 narrowing casts require disjoint source
  and result storage even at the same operation boundary. An input view must
  provably start at its allocation carrier's base; a shifted or unknown offset
  keeps that root live through the write. Every input view of the same root
  must satisfy this condition, not just one of them;
- **soft unit-weight pairs** for lifetime-compatible physical reuse that the
  built-in recognizer identifies as a cross-resource WAR or WAW handoff; and
- a hard arena-capacity bound. Capacity and correctness are never traded for a
  lower reuse cost.

On A2/A3 the scalar-column FP32 overload of `tile.row_expand_add` also permits its result
to reuse the matrix operand's base on its final read. The target checks arity and dense
matrix geometry. Allocation checks that the matrix owns its storage, since a window
can begin at offset zero yet retain a wider parent pitch. The column stays disjoint.
The packed-column and explicit-scratch forms have separate native memory behavior.

`tile.sel` declares its value reads, result write, and scratch write explicitly.
DSA-RP may reuse a final-use value operand's base for the result, but the mask
and scratch remain no-alias operands. Scratch also retains the written-workspace
hazard constraints, including across loop iterations; access evidence never
overrides those correctness constraints.

### Recognizing a handoff

Reuse is safe to charge only when the earlier allocation's accesses are not
already guaranteed to finish before the later allocation's first write. The
recognizer therefore keeps, for each allocation, the **maximal accesses** under
the guaranteed execution order and the complete **minimal initial-write
frontier**, rather than one access per resource. An ordered successor retires an earlier terminal only where that successor executes. If
a DMA load is read by a vector instruction in one arm of an `if`, the load remains
terminal on the bypass. For small frontiers the recognizer records which lexical arms
retire each terminal, folds complementary arms at joins, and checks whether the incoming
write can take the bypass. An intervening early exit can bypass even complementary readers, so the earlier terminal is retained. Above 32 terminal entries it retains the conservative union.

A value dependency can establish reachability. Completion across resources
requires a physical dependency, such as a consumer reading a produced tile's
payload. A descriptor use alone leaves the earlier access outstanding.
An ordinary GM store and reload can propagate completion when the storage
origin, dtype, and exact nonempty window match. A reload through the returned
tensor and a reload through the original destination use the same test. Empty,
partially overlapping, and unresolved windows do not discharge the store.

A reverse whole-buffer handoff needs a shared loop that may execute again. An enclosing
zero-trip loop rules out the endpoints. A one-trip loop cannot carry the handoff itself,
but an enclosing repeating loop can. An unknown count leaves a possible soft penalty.

A pair is promoted when some maximal access of the earlier allocation and some
first write of the later one use **two different abstract resources**, both
allocations have a complete, classified, full-allocation access set, and the
initial write is verified. Same-resource, partial-view, structurally ambiguous,
and incomplete cases stay unpenalized, as do pairs already separated for
correctness or pipeline intent. Two endpoints of one operation are an
in-place aliasing question for that operation's contract, not an optional
reuse, so they are left to the same-base-or-disjoint relation above.

A DMA that needs a scalar lane of a vector result cannot issue independently of that operation.
The forward proof checks the lane against the bytes written, excludes intervening writes,
matches execution scopes and follows a bounded scalar SSA path into the load index.

An access is identified by a target-independent route — its source and
destination memory classes — which names the engine class that must complete.
The active backend supplies the operation's issue pipe. An unclassified access
leaves its allocation ineligible for recognition. If a transfer uses an
unsupported memory class such as Scaling, the entire access route stays
unclassified. Its allocations still participate in hard lifetime and capacity
checks. The recognizer never invokes or simulates ptoas.

The Tile lowering path also recognizes an ordinary Vec-to-GM `tile.store`
with a static explicit ND partition. It proves that the partition consumes the
whole local allocation in row-major order, in complete DMA blocks. Dense
reshapes and byte-preserving reinterpret views can supply this proof. Partial,
pitched, packed, atomic, and FIXPIPE transfers do not qualify. A terminal MTE3
read of this form can price reuse with an exact whole-allocation MTE2 load in
the same branch and loop context, in forward execution order. A reload of the
store result or of a tensor with the same known GM base cannot supply this
additional witness. The GM dependence can require ordering at any local
placement. All previously recognized relations retain their unit cost.

On the A2/A3 Tile path, unary `tile.col_expand` supplies only its second
argument as payload. The first argument supplies the result shape and validity.
For a positive, full-width destination, the recognizer can prove that the
instruction reads the complete aligned source row. A dense, fully valid
destination on a separate allocation gives a whole-allocation write.
`tile.gather_mask` reads one source and compacts the selected lanes into a
separate result. For supported static patterns and dense, fully valid shapes,
the result can be proved a whole-allocation write even though the source is
tracked only by an upper bound. The masked source cannot witness an exact
handoff. Indexed gather has separate index and scratch operands and retains
the existing conservative classification, including on the selected Buffer
IR path. A5 uses different native access forms and does not use these proofs.

These operand proofs can add a forward Vec/DMA penalty when both handoff
endpoints have exact whole-allocation footprints in the same branch and loop
context. For example, the result of a fixed-mask gather can later supply an
ordinary Vec store that hands off to a separate full-tile fill. A fully
proved gather result can also feed an explicit ND store. That store still
needs an independent whole-tile load to witness a handoff. A partial gather,
atomic store or reload from the stored tensor cannot supply this proof.

Ascend lowers `pld.tile.remote_store` to a `pto.tstore` into a partition of
the peer's memory. The access report records `unknown_remote_release` in
`local_source_completion` because the recognizer lacks an event proving when
the transfer releases its local source tile. Ordering a separate GM transfer
only establishes a dependency for that transfer.

For a fresh MAD or the accumulator operand of `tile.matmul_acc`, the pair
explanation reports whether the instruction initializes or accumulates.
In up to two statically counted sequential loops it reports the first lexical
iteration tuple separately from the later tuples, within a total budget of
eight tuples. For example, `init_cond=(k == 0)` initializes on the first
iteration of `range(4)` and accumulates on the remaining three. Dynamic bounds,
skipped or unresolved execution, and a larger iteration space remain unknown.
A partial tile can initialize its product while other bytes
of the allocation remain live, so this evidence cannot establish a whole-root write.

`testing.explain_dsa_reuse_penalties` reports one interval pair before placement.
It includes the production edges, which rule emitted the requested edge,
operand roles and footprints, and any proved GM value dependence. For the
operand-role rule it also includes the forward witness when available. Local
asynchronous completion is reported separately from GM dependence and indexed
order.

For an accumulator handoff, the optional `program` argument supplies caller storage evidence.
`gm_disjoint_parameters` lists (FIX destination, MAD input load source) parameter indices proved
disjoint across every call in that program, including forwarding wrappers and asynchronous submits.
A fresh `tensor.create` has distinct storage from a different live creation or incoming argument.
At a sequential call site, a direct fresh argument is also disjoint from an existing tensor
whose definition dominates the creation, even if a branch join leaves its exact origin unknown.
Two external arguments, missing arguments and unresolved views that could alias leave the relation unknown.
Caller proofs examine up to 32 call edges per path. The cache uses the remaining
depth for each query, and a recursive cycle leaves the relation unknown.
Caller evidence clears the GM check only when it covers every outstanding GM load.
An all-pipe fence before FIX can instead prove that earlier input loads have completed.

On the A2/A3 Tile path, DSA-RP can add one `accumulator_fix` preference from a terminal
boxed FIX read to an independent MAD that first initializes the entire incoming Acc
allocation. The preference uses the exact paired FIX and MAD byte windows. Existing
whole-root preferences take precedence. The witness identifies the FIX input and MAD write
in one visit of their shared sequential loop prefix. Unguarded handoffs assume loop entry.
For guarded dynamic loops, one input assignment must satisfy the loop bounds and all
enclosing guards together. Extra MAD loops must reach their first visit and the first
MAD must initialize the entire incoming allocation. Shared induction variables remain
symbolic when evaluating the initializer.

The planner checks for completion between the FIX read and the first MAD. Synchronization
outside that interval is irrelevant to this check. An intervening fence or unmodeled
synchronization can prevent the preference. The issue proof separately checks that the
MAD's operands and indices are available along this path, that preceding loop visits do
not overwrite operand storage, and that outstanding GM input loads are disjoint from the
store. Partial writes, a live accumulator input (`accumulates_live_value`), and unresolved
control, completion or issue dependence prevent the preference. The supplemental search
admits up to 128 candidate pairs and shares the lazy caller storage index across the program.

An operand's optional `physical_footprint` reports byte bounds for
ordinary A2/A3 Tile-path Vec-to-ND stores, dense literal fills and boxed accumulator MADs. Each reported
set has an allocation-relative `offset`, a row count `rows`, and a `pitch` and
`width` in bytes. Row `i` covers `[offset + i * pitch, offset + i * pitch + width)`.
`logical_valid_rows` describes the valid element lanes. When the access executes,
`must` is a lower bound and `may` is an upper bound on physical bytes read by a
store or written by a fill or MAD. `None` means the bound is unknown. Zero rows means an
empty set, as with a statically empty ordinary store that Tile lowering elides.
A dense whole-allocation fill gives equal write bounds. `tile.set_validshape`
remains a metadata-only access.

For a supported MAD, the Left operand gives the valid row count and the Right operand gives
the valid column count. When the MAD writes all physical rows and a whole number of 16-column
boxes, these boxes occupy a contiguous prefix of the ordinary A2/A3 accumulator. For example,
a 16 × 256 INT32 product writes 16 KiB even if the allocator reserves 32 KiB. The write bounds
apply to both initialization and accumulation. Only a proved initialization covering the entire
reservation establishes whole-allocation first-write coverage. Partial boxes and unresolved
descriptors have unknown physical bounds.

For each Tile operand, the Ascend backend checks the operation, operand
position, access phase, dtype and issue pipe. Ordinary DMA, literal fills
and pitched store rows have separate eligibility rules. DSA then resolves
the view, validity, alignment and allocation extent. It keeps the guaranteed
and possible byte ranges as compact rows relative to the allocation base.
The planner and the explanation use the same bounds. Extra proofs, such as
the result footprint of a gather from a slice, can refine the explanation
without changing placement.

The ordinary store emits `pto.partition_view` and `pto.tstore`. The diagnostic
requires a rank-two ND destination, static source extents, a verified local
allocation and aligned source geometry. It composes nested subview offsets
using the inherited physical pitch and checks that the slice size and any
explicit valid extents agree with the inferred result. InitMemRef may annotate
a nested slice using the intermediate logical width, while the native subview
retains the physical pitch. Symbolic or conflicting validity updates, ambiguous storage,
unsupported layouts, targets and descriptor limits produce a `reason` when
a bound is unavailable. The diagnostic represents the rows compactly. For
a store whose origin, pitch and valid width are multiples of 32 bytes, each
burst reads whole UB blocks and skips the gap before the next row. The
read bounds coincide. Placement can use those exact rows.

For a four-row FP32 or INT32 tile whose physical and valid widths are eight
and six elements, the read lower bound is `[0,24)`, `[32,56)`, `[64,88)` and
`[96,120)`. The read upper bound covers the proven 128-byte allocation.
`TStoreUb2gmNd2nd` specifies four 24-byte bursts with the UB gap encoded in
32-byte blocks. A2/A3 lowers the transfer to `copy_ubuf_to_gm_align_b32`.
The burst descriptor specifies the required lanes and leaves physical reads
of padding unresolved. [Pinned burst descriptor](https://github.com/hw-native-sys/pto-isa/blob/01439aa71c1affc1751d60efa55324978bcfc533/include/pto/common/arch/memory/tstore_common.hpp#L365-L395), [pinned A2/A3 implementation](https://github.com/hw-native-sys/pto-isa/blob/01439aa71c1affc1751d60efa55324978bcfc533/include/pto/npu/a2a3/TStore.hpp#L18-L30).

`testing.explain_dsa_loop_placement(function, offsets)` checks absolute Vec
bases keyed by the original pre-allocation interval IDs. It uses the strict
DSA problem from the allocation pass, including active backend capacity,
alignment, reserved prefixes and hard alias constraints. `peak_vec_bytes`
includes the reserved prefix. The diagnostic supports A2/A3 Tile IR with Vec
as the only allocated pool and one top-level sequential loop with straight-line
local accesses. GM tensor arguments are allowed.

Witnesses index the store read and the later write in `accesses`. Both
operands' `translated_must` and `translated_may` use absolute Vec byte
coordinates. `raw_must` and `raw_may` give the intersections of those bounds.
`first_must` removes bytes an earlier write may touch, while `first_may`
removes bytes an earlier write must touch. A write that is first for some
bytes may be preceded by a different write to other bytes. Completion of
an asynchronous read is separate. An all-pipe barrier can prove completion
when it executes between the endpoints on every covered path.
`local_data_flow` records fill-to-store SSA dependencies as access index pairs.

A forward witness requires a reachable iteration on the worker. A carried
witness also requires a positive invariant step and a successor below the
stop. For signed bounds with `i < stop`, the check
`uint64(step) < uint64(stop) - uint64(i)` compares the positive step to the
exact distance without overflowing signed addition. Zero trips produce no
witnesses, and one trip produces only forward witnesses. Runtime bounds
produce conditional witnesses for established invariant views and effects.
Event assignment and wait counts are outside the diagnostic's scope.

The report sets `complete` to false when a proof is unavailable or a budget
is reached. Limits are 32 Vec roots, 64 loop operand accesses, 32 spans per
access, 256 witnesses, and 4,096 segment operations. Adjacent dense rows
combine into one span. A missing upper bound is distinct from an empty bound.

`directional_proofs` qualifies the bytes of the outgoing access and incoming
write independently. It partitions constant root-relative spans at access
boundaries. A later access can cover an earlier one only on an execution that
reaches it, for bytes it touches, and with evidence of completion. The incoming
proof checks the first access to the candidate bytes on each modeled path,
including paths that bypass the proposed writer. A later partial or unclassified
use can leave the incoming proof intact while blocking a later handoff from
that root. A scalar lane write defines its lane and inherits the other lanes
from its input.

Directional qualification supports up to 16 enclosing branches and loops combined. At greater nesting depths it reports `control_depth_limit` and uses the existing placement rules.

The bounded analysis models Boolean input guards and constant induction values.
An unconditional forward handoff in a counted loop can be conditional on
entering the body. A backedge requires two feasible consecutive iterations.
Unknown control flow, unsupported access effects and analysis limits produce
explicit unresolved facts. A matching all-pipe barrier can prove completion on
paths that reach it. SSA flow through an index, predicate or yielded value and
same-window GM RAW appear as separate evidence. The diagnostic derives these
facts from Tile IR before placement.

On A2/A3 Tile, the directional proof can price an exact terminal MTE3 store against a first V write
by literal fill, dense FP32 `tile.adds` or `tile.muls`, or direct FP32 ↔ FP16/BF16 conversion.
Conversions require distinct dense roots and matching fully valid rectangles.
Both spans must cover their allocations at their respective element widths.
The source root must have classified exact accesses with known issue pipes.
Successful first-write coverage allows later partial uses of the destination.
The writer requires full valid rectangles at its execution site. A bounded
check inspects reaching descriptor updates through aliases, including possible
updates on an earlier visit. An unconditional full restoration can establish
validity at a later access. The writer's input values must be defined before
the store, with the input tile storage stable until the write. Guards and
intervening descriptor updates affecting that input also need values
available before the store. A previous loop visit can leave a descriptor
update even if its branch is inactive on the current visit. Distinct GM
parameters do not establish this independence.
An all-pipe barrier that completes the store on the candidate path, unmodeled
manual synchronization, declared or external roots, and hard separations
exclude the additional preference. Directional eligibility depends on the actual loop scope of each
root. A sequential loop elsewhere in the function does not disable a straight-line
pair. All accesses of each root must share a scope, and the two endpoints must
have the same enclosing loops. Unknown trip counts, mixed scopes and software
pipeline membership supply no directional witness. Existing store-to-load preferences retain
their GM alias checks.

The carried directional rule can price an exact terminal Vec store and an independent
whole-allocation literal fill in two consecutive visits to the same counted sequential
loop. Guard evidence can establish that the store and fill run on different visits,
including when the store appears first in the loop body. The analysis checks that the
fill first defines its bytes and that they have no intervening accesses on the store's
visit. It also checks that the store can remain outstanding and that its terminal bytes
are untouched before the fill on the next visit. An intervening all-pipe barrier that
executes completes the store. Unknown trip counts, unresolved guards or fences, and
software-pipeline membership prevent this proof. The activation records the store and
fill sites and the crossed loop with `next_iteration`. Both directions can
contribute byte-window alternatives to the same unit cost. The separate
per-function carried analysis reserves up to 65,536 for the sum of squared
root access counts and 1,048,576 for the sum of cross-root access products.

The same rule emits a paired byte-window preference for an ordinary store
from a static, block-aligned contiguous Vec slice. The incoming write still
covers its allocation. The two half-open windows are relative to their own
allocation bases. At equal bases an old slice at `[64,96)` and a new write at
`[0,32)` incur zero cost. Moving the new base by 64 bytes makes the physical
windows overlap. Alternatives for an allocation pair charge a single unit
if any overlap. Duplicate views cannot multiply that cost. An existing
whole-buffer preference already covers that pair.

For an ordinary A2/A3 Tile store with exact row bounds, adjacent rows
coalesce into a single span. Separated rows retain the same store identity
and contribute one window each. An ordered later access can split a
terminal span into multiple surviving windows. For example, four 32-byte
reads at pitch 64 leave room for a 32-byte fill at offset 32 within a
256-byte allocation. The directional analysis allows up to 32 fragments
and other accesses combined per root, 16 store-fragment and writer pairs
per allocation pair, and 32 distinct activation windows. Exceeding a limit
discards the affected directional proof in full. Unresolved padding,
dynamic local geometry and unknown ownership cannot establish exact rows.

For example, a store that reads 32 bytes per row at a pitch of 64 bytes
has exact bounds at both 16 and 17 rows. With one subsequent full write,
16 rows fit the pair budget and can produce a preference. The seventeenth
row exceeds that budget. The explanation still reports the exact rows,
but the planner emits no directional preference for the pair.

The cost models overlap of accessed bytes. Synchronization insertion can
still depend on the enclosing tile. In the four-row example above, moving
the fill from offset 0 to 32 under PTOAS 0.80 with A2 synchronization
insertion replaced an MTE3-to-V set/wait pair with a vector barrier for
`tile.slice`. The same move with `tile.set_validshape` retained the pair.
A zero overlap cost therefore gives no latency guarantee.

Ordering comes from a chain-cover reachability index rather than per-statement
transitive predecessor sets. Each abstract resource is one completion-ordered
issue chain, so adding that chain order to the statement dependency edges makes
the resources a chain cover of the happens-before order, and one vector clock
per statement answers a query by reading a single component. Composing the two
kinds of edge is what the completion model already assumes: if two accesses are
ordered on one resource and a data dependence orders the second before a third,
the first is ordered before the third as well.

The explicit pair model is output-sensitive. With `B` reusable buffers in one
InCore function, a kernel can contain `Theta(B^2)` lifetime conflicts or
candidate penalty pairs, and no pair enumeration can be cheaper than the pairs
it must report. The ordering index costs `O(V + E)` for a fixed resource count,
times the control nesting depth for the per-region dependency graphs.
Within each memory space, the sweep indexes candidates by resource. It admits
cross-resource pairs when `last_use_point <= def_point`. At equality, promotion
checks the effective read/write intervals and rejects overlaps. Hard separations,
shared operations and incompatible paths can also rule out a candidate.
The initial-write frontier can compare every pair of accesses to an allocation.
Testing a candidate pair can compare each terminal endpoint with each initial
endpoint in both directions. The fixed set of canonical placement orders
takes `O(B^3)` worst-case time and `O(B^2)` space: each buffer can try `O(B)`
offsets, and the first-fit hard-range or same-base-or-disjoint feasibility
checks can scan `O(B)` neighbors per offset. The soft-cost boundary sweep
does not eliminate these feasibility scans. With `W` paired windows in an
unrestricted solver input, each constructive order spends up to
`O(W (B + log(B + W)))` additional time and `O(W)` space on window boundaries
and their candidates. The production recognizer bounds alternatives per
allocation pair. If every constructive order
fails, a feasibility-only exact fallback explores aligned placements up to a
fixed 100,000-candidate work budget. This is a documented exception to the
general pass-complexity policy for the opt-in `DSA_RP` planner; it is
function-local, uses a fixed number of constructive restarts, and bounds the
otherwise exponential fallback explicitly. The explicit legacy `PYPTO`
planner retains its sequential allocation path.

Canonical greedy tries offset zero, reserved-range ends, and aligned tops of
already placed hard or whole-buffer soft neighbors. For a given placed neighbor,
each paired window defines an interval of candidate bases that incur its cost.
The solver adds alignment-adjusted starts and ends of the union of those intervals
for each preference. The boundary sweep and the final objective use the same
half-open intersection rule. For each buffer the solver chooses the candidate
with the lowest incremental penalty, then the lowest address. It evaluates
several deterministic orders and retains a feasible penalty-blind first-fit
placement as an incumbent. If weighted placement fails, it retries without soft costs using
both the previous orders and the orders generated from geometry alone. All feasible retries
compete under the original objective. Every selected placement is checked by an
independent validator before writeback. If no constructive order finds a
placement, the exact fallback either returns a feasible witness, proves that no
placement exists, or reports that its fixed search budget was exhausted. Budget
exhaustion is diagnosed separately and is not reported as insufficient memory.

Pipeline intent uses a strict-then-soft policy:

1. Run canonical greedy and its bounded exact fallback with every requested
   cross-stage pipeline separation hard.
2. If the strict problem is proven not to fit, or if the exact fallback reaches
   its work budget, relax only pairs whose sole hard reason is pipeline intent,
   price the relaxed pairs, and search again.
3. If the selected placement overlaps a relaxed pair, emit the
   `PH-DSA-001` performance diagnostic. All semantic and target-hazard
   separations remain hard. If the relaxed exact search proves no fit, report a
   compile-time OOM/no-fit error. If it reaches the fixed work budget first,
   report search exhaustion without claiming that capacity is insufficient.

The optional placement diagnostic follows the same strict solve and any retry.
It distinguishes pipeline pairs eligible for relaxation, pairs actually relaxed,
and penalties activated by the chosen addresses. A relaxed pair contributes
its weight only when its ranges overlap. Its base weight is one. An
independent, executable scratch handoff adds one more unit. A windowed edge
contributes its weight once even if several paired windows overlap. The solver
uses this same calculation for the objective. The diagnostic identifies buffers
by allocation interval so that repeated variable names in unrolled code remain
unambiguous.

#### Evidence required for production reuse penalties

Start with the physical read, the write that could reuse its bytes, and the
execution order that lets the two overlap. State the storage, pipe, dependency
and completion facts used to reach that decision. Dtype and layout checks
must follow a hardware or lowering contract. Document work bounds and the
fallback for unknown facts. Test a different geometry or operation schedule
that preserves the hazard, plus a control that removes it. Catalogue timings
motivate experiments. A measured address, transfer size, operand combination
or statement count cannot by itself justify a production rule or weight.

On A2/A3 Tile IR, `matrix_operand_refill` uses the ordinary indexed sweep.
A terminal matrix read of a Left or Right root and the first MTE1 write of
another root in that pool can overlap. An L1 extraction may read only a
subregion of its source while defining a whole destination. Qualify those
operands separately. The forward proof requires a strict lifetime gap, whole
unslotted operands, a common execution and no intervening completion.
For a shared dynamic scope, one Boolean assignment must admit loop entry,
execute both endpoints and bypass intervening fences. Pairs in the scope share
bounded entry facts. The proof is independent of the other operand and the next
consumer. FIX-to-MAD analysis still requires an initializing write.

For `guarded_acc_store`, follow an accepted refill from its terminal MAD
to the MAD consuming the incoming operand. For an existing whole-root Acc
penalty, add one unit at most if a full FIX read can remain outstanding
at both initializing MADs. One assignment must reach all three sites
without an intervening completion. On the same loop visit the masks must
prove all three possibilities — the store and both products together,
the store alone, and both products without the store. Splitting an
equivalent predicate across branches cannot earn this extra unit. Bound
the operand uses and partner search by the directional access limit.
Unknown execution, excess fan-out or a completion fence leaves the
original penalty unchanged.

The pair explanation can also report `accumulator_drain_refill_exposure`.
It follows the terminal L0 read through the actual MTE1 refill to its first
consumer and proves that both initializing MADs can issue independently
while the FIX read is outstanding on one common execution. The diagnostic
uses the recorded physical operands, producer addresses and completion
checks. It is separate from the calibrated surcharge above.

For staged Acc, an unsplit FIFO export or the union of fully valid FIX
source views must cover the old allocation. Every contributing read must
still be able to overlap the first full initializing MAD of the next
generation. A conditional initializer must hold on the first reduction visit.
The recognizer orders roots by first payload and sorts drain ranges within
each root. It prices each qualifying adjacent pair once, regardless of view
order, consumer count or reduction length.

On the A2/A3 Tile path, `mat_transfer_refill` pairs terminal MTE1 reads with the following run of MTE2
fills in the same panel scope. The first MAT read after any fills starts a new run, even across scopes.
Check all pairs before placement, skipping the entire transition if it exceeds 64 pairs. A separate per-side
search covers partial loads across independent transfers to the other operand. Each proven pair costs one
unit if any of its byte windows overlap.
A nested read uses the final visit of each extra sequential loop (one to eight statically known visits)
under the panel's guard. Its slice origin must resolve without sampling. A backedge crosses the panel loop.

A bounded sample must reach both sites. Advance only the panel IV and keep outer indices, worker and inputs.
Check outgoing fences at the exact terminal suffix and incoming fences at the first successor suffix. An ALL
fence counts unless its guard is false with those bindings. Trace load addresses to SSA values and read-only
index tensors. Require caller disjointness from intervening GM stores for all sources. Static outbound FIX
notifications are allowed. Inbound waits and unknown effects block the proof.
The backedge search caps transfer roots and effect records at 64 each and has 262,144 sampling
units per function. Forward cross-operand sampling has its own budget of the same size.

After a backedge witness, `mat_stream_overlap` adds a unit reuse penalty for each other eligible pair
in those streams in the same loop, keyed by GM parameter and operand side. Direct witnesses take priority.
Each unordered pair pays once for whole-root overlap. This stream-level estimate can include
mutually exclusive alternatives. It has no dynamic activations and makes no prediction about
the number or placement of synchronization instructions.

For ordinary rank-two ND-to-NZ loads, each C0 group of columns uses 32 bytes per row with group pitch
equal to 32 bytes times physical tile height. Count only valid lanes of a partial column group and exclude
padding. Noncompact MAT-to-L0 reads use the static rectangle. NZ-to-Right transposes require 16-column
alignment even with four-byte elements. Full blocked NZ loads use the same C0 pitch. One-byte Right
transposes use the compact ISA path. Require full validity and aligned 32×32 transpose bricks. Unknown
validity or layout blocks the proof. A payload proves neither whole-allocation initialization nor completion.

MAT transfer placement is a separate, empirical A2/A3 preference. Index
MTE2 loads by loop, pipeline, GM source and stage. Adjacent stages with
unique definitions and equal physical extents qualify when their lifetimes
overlap and the later load can overlap the earlier MTE1 read. Single visits,
ambiguous stages and unproved execution receive no preference. The stream
index takes `O(A log A)` time for A recorded stage memberships.

The solver minimizes reuse cost, then maximizes `separated_bytes`, then minimizes `address_overlaps`.
Exact ties retain the incumbent. Each pool's capacity is a hard limit. Pool peaks, their sum and
their maximum serve only as diagnostics.

A pair earns credit when the earlier stage's last MTE1 destination and the next stage's first
destination occupy disjoint L0 ranges. For that pair, count corresponding byte positions on
opposite sides of the MAT midpoint (256 KiB for a 512 KiB pool). This empirical preference may
increase peak usage within capacity and makes no claim about physical banks. A guided order
considers the midpoint alongside all ordinary candidates, preserving hard constraints.
`address_preference` reports the boundary and interval pairs separately from reuse penalties.
`consumer_guards` names each pair's L0 destinations. When the first MAT load after the staged
reads continues a stream outside the loop, `avoid_overlap` records which MTE1 reads may still
be outstanding. Each overlapping pair adds one to `address_overlaps`.

The pair explanation can also report `mat_transfer_overlap` for two live
MAT allocations. It follows the MTE2 definition, each bounded MTE1 read and
the reaching L0 consumers. It reports the proven read and load extents in
their own allocation coordinates when those issues share an unfenced visit.
This includes straight-line code, such as a lowered one-visit loop.
Distinct sources and unequal extents are supported by this diagnostic.
An incomplete read list, an unresolved physical extent or a shared L0
destination leaves the wider opportunity unproved. The calibrated address
preference continues to require the stage correspondence above.

`dynamic_store` pairs a terminal MTE3 read with a first MTE2 write or
independent literal fill across adjacent sequential visits. Each store has
its own allocation-relative window. A directly addressed dynamic slice can
use the offset evaluated for that visit if its full valid extent follows the
original row pitch. A reshape must preserve a proved contiguous region.
Unknown effects, unresolved bounds, partial incoming tiles and software
pipelining block the proof. A load requires disjoint GM bindings at every known
caller for all prior stores. An unresolved earlier input DMA blocks later loads.
A fence inside the body blocks this proof. A fence outside the loop cannot
retire the store between visits.

`vector_read_refill` uses the same adjacent visits to pair a terminal
vector read with a first MTE2 write. On A2/A3 the backend identifies
direct floating conversions, floating row reductions, out-of-place
padding copies and functional pointwise operands with matching full
extents. A payload must cover its dense root or an aligned contiguous
window within that root. For moving slices the offset comes from the
read visit. Separate visits retain their individual windows, so the gap
between them carries no cost. A reshape must preserve physical coverage.
A pad value cannot add bytes when every
source element is valid. Aliases with another operand or the result
block the proof. A private terminal workspace read can independently
conflict with the same loads. It uses the staged workspace analysis and
a conservative whole-root cost because the exact scratch rows may vary.
The backend identifies the source whose full validity implies a scratch
read. An unknown width or a mask that may select the single-repeat path
does not establish that read.
The incoming root's lifetime must end strictly before the prior root is
defined within a visit. Each eligible pair pays at most one ordinary
handoff cost. The proof gives no permission to reorder instructions.

The same pair cost also applies to a forward handoff from the final visit
of a repeating sequential loop to an independent inbound DMA on exit.
The proof uses the last recorded payload or private workspace read, a known
trip count of at least two, a shared enclosing path and the common execution
and completion checks. It requires a strict lifetime gap, whole descriptors
and no GM writes in the loop. It checks up to 32 following issue nodes.
An unproved DMA, control transfer or missing operation ends the search.
This operand proof does not promote an incomplete whole-operation summary.

For nested loops the evaluator binds enclosing sequential indices to their
first visit under the same inputs used for validity and address evaluation.
It uses at most 128 expression nodes per query and depth 16. Views of a
fresh caller allocation preserve its storage identity. Two views of the
same allocation still alias. Forwarded GM parameters, including outputs,
still require a disjointness proof at every call site.

In staged Vec loops, the last MTE3 drain and first MTE2 prefetch of the same stage can incur a
whole-root cost on adjacent visits. The proof checks fences, source invariance and scalar issue
dependencies. Distinct GM parameters allow a score even if they can alias, which cannot justify moving an
instruction.

A scratch turnover pairs the last compatible workspace access on a path with the next visit's first
compatible prefetch. Each use must satisfy its scratch contract. A2/A3 Tile FP16 and FP32 row sum,
minimum and maximum bypass scratch if the physical source row fits in one 256-byte repeat. A short
valid tail alone is insufficient. An unused descriptor retains storage and leaves the last payload
access intact, even for whole-root handoffs. Dense aliases may share a workspace. Payload uses,
escapes, later possible workspace uses or GM writes on the overlapping path block the proof.
The guard must recur through an invariant predicate or exact matching visit masks, and the stage
pair must have an eligible pipeline separation.

The loop query examines up to 128 statements per body, bounding the product
of possible stores and writers. It checks adjacent pairs among the first
eight visits, using block zero and a positive unit stride for a scalar step
when needed. The address origin plays no part in evaluating loop bounds.
The checked evaluator uses the same worker, stride and zero integer origin
for both byte windows and the enclosing branch. A different assignment
that reaches the branch cannot justify the backedge.
A subblock-zero sample supplies positive evidence only. A terminal arm's final
return cannot skip another statement. An earlier return blocks the proof.
This conditional witness can only add a soft cost. It never establishes
a trip count, a hard separation or a completion guarantee.
Distinct windows from different visits remain distinct paired alternatives.
The pair carries one unit of cost and retains the previously qualified
events if a complete extension would exceed the 32-event limit.

`python -m pypto.tools.dsa_catalogue` inspects serialized pre-allocation IR for store/vector, vector/input, store/load, rotary staging, dynamic store, reduction scratch, semantic alias and same-root reuse patterns. Its `production_edges` use the same caller information as placement. Pair explanations identify `dynamic_store` edges and report function-wide acceptance and rejection counts on request.

Add `--explain-placement` or call
`inspect_program(program, function_name, explain_placement=True)` to include a
`placement` record. Use the same pre-allocation program and backend as the build.
The catalogue requests DSA-RP for this inspection and respects functions delegated
to PTOAS. It leaves the input IR unchanged.

- `production_edges` still lists the preferences found before solving. Compare
  `strict_attempt` with `relaxed_attempt` to see whether the solver retried.
- Use the interval IDs in `buffers` to join the selected offsets, hard separations
  and effective penalties. Each penalty records its original weight and origin,
  effective weight, and contribution at the selected offsets. For a successful
  solve the contributions sum to `objective.reuse_cost`, subject to saturation.
- `--offset` only scores the requested pair at hypothetical addresses. It never
  alters the placement or the objective.
- `recognition_work` counts work for this function's indexed recognition. It
  excludes extra pair explanations and solver search. These counts describe
  compiler work and cannot predict device latency.
  It counts local operand occurrences before filtering, frontier comparisons,
  candidate pairs, endpoint tests and bounded-analysis fallbacks. The control
  index reports guard expression nodes (`guard_nodes`), statement/visit/assignment
  combinations (`execution_scenarios`) and fence range extensions (`fence_probes`).
  The `directional_*` counters report cached terminal states and their
  local access probes, visit-pair and fence queries, intervening access
  probes. The `directional_budget_fallbacks` counter counts roots declined
  by either reservation. Pair counts include the indexed sweep's unique
  pairs plus supplemental handoff candidates. Only the effective penalty
  list determines the objective.

A skipped function, an empty allocation, and a failed capacity precheck have
no solver attempt. An unsuccessful solve retains its actual status. In each
case the selected offsets, objective and penalty contributions are unavailable.

#### Offline activation pricing

`pypto.tools.dsa_pricing` evaluates the representative activations accepted
for strict production edges. The caller selects the pre-allocation function
and backend. Omitting `pairs` requires coverage of every strict edge.
The collector checks the strict graph before requesting up to `pair_limit`
pair explanations (64 by default) in one batch
and rejects requested pairs without an accepted production witness.
It lists inferred `mat_stream_overlap` pairs in the error because they have no execution events.
Pass only witnessed pairs via `pairs` to price that subset. The collector does not enumerate other handoffs.

An event key contains the terminal and initial operand sites, iteration
relation and crossed-loop ID, when available. A `window_group` identifies
the fragments outstanding together. For example, a conditional second store
can retire the first half of an earlier store. Supply separate counts for
the bypass (full range) and the taken path (remaining half), including zero
for an unobserved group. Pitched rows in the same group share a count.
Collected keys include a fingerprint of the event schema version, analysis
semantics version, serialized input IR, function, backend and group windows.
The schema version tracks event key and group encoding. The analysis version
tracks the meaning of each activation and its count. The evaluator rejects
profiles with keys from a different fingerprint, including unversioned keys.
Recollect keys and counts when the input, target or either version changes.

Byte windows are relative to
the two allocation bases in terminal-to-initial order. If any alternative
window overlaps at the supplied offsets, the event contributes its
caller-supplied occurrence count once. Counts add across distinct events.
The evaluator requires offsets for both operands and counts for the
overlapping events. A visit count alone does not establish an event count.

```python
from pypto.tools.dsa_catalogue import inspect_program
from pypto.tools.dsa_pricing import TimingModel, collect_pricing_events, evaluate_pricing

catalogue = collect_pricing_events(function, program, pairs=[(old_id, new_id)])
placement = inspect_program(program, function.name, explain_placement=True)["placement"]
offsets = placement["selected_offsets"]
assert offsets is not None
result = evaluate_pricing(
    catalogue,
    offsets,
    observed_counts,
    timing=TimingModel(operation_durations, mandatory_dependencies, forward_occurrences),
)
```

Use the same owning program for collection and placement. The caller
supplies `observed_counts` keyed by the collected events. For frequency
scoring alone, omit `timing`. To compare critical paths, supply one named DAG
node per timed operation occurrence and its duration in a consistent unit.
`mandatory_dependencies` lists ordered operation pairs. For each scored
forward event, `forward_occurrences` maps its event key to a sequence of
distinct terminal-to-initial operation pairs whose length matches the
observed count. The evaluator computes one longest path using the mandatory
edges and another after adding the active forward constraints. The delta
uses the duration units and carries no device performance estimate. The
timing report lists active carried events as unscored. Their frequency scores
still use the supplied counts.

Offline evaluation covers the strict events. The placement objective also
includes demoted pipeline-stage separations, listed in `placement["relaxations"]`.
The field `pipeline_turnovers` records the operand sites and stages of
qualifying scratch handoffs. Their extra cost applies only on relaxation.
Offline evaluation leaves production recognition, placement and writeback unchanged.

> **Toolchain requirement:** `DSA_RP` relies on ptoas InsertSync recognizing
> physical range overlap across distinct allocation roots. Use a modern ptoas
> containing the tile-native memory planner and its cross-root local-overlap
> analysis (PTOAS PR #913 and follow-up fixes). Older releases that compare
> allocation-root identity without comparing planned physical ranges are not
> compatible with DSA-RP placements.

The model, recognizer, solver, validation, and writeback are all in-process.
The diagnostic is read-only. The allocator accepts no external placement or
replay input.

### Sequential `PYPTO` policy

- Each memory space has its own address space starting from 0 unless `system.reserve_buffer` already reserved a leading window in that space
- Addresses are 32-byte aligned: `next_addr = align32(current_addr + size)`
- MemRefs are sorted by name for deterministic allocation order
- DDR MemRefs are skipped (addresses managed externally)

**View MemRefs (slices) share one slot**:

MemRefs that share the same `base_` Ptr (a root allocation plus its `tile.slice` views) are co-located in a single slot sized by the largest member, since every view physically aliases its parent. Each member keeps its own relative offset within the slot: `new_addr = slot_base + member.byte_offset` (the relative offset InitMemRef computed). The root sits at `slot_base`; a view at row `k` sits at `slot_base + k * row_stride`. This matters for chains where a view's offset is not re-derived at codegen — e.g. a `tile.reshape` of a `tile.slice` does not emit `pto.subview`, so its `pto.alloc_tile addr` is read directly from this MemRef offset.

A symbolic relative offset is never dropped. Such an offset appears when a view's slice offset is a scalar Var — a constant bound inside an `if`, loop, or `pl.spmd` body, where Simplify does not substitute it, or a genuinely runtime row — as well as for a declared allocation's runtime slot index. Collapsing it onto `slot_base` would make a reshape of that slice read the parent's first rows. The pass first folds every scalar Var assigned exactly once to a constant into the offset, so a constant row yields a constant address; this is required, because the final Simplify later substitutes such a constant into the statements and deletes its binding without remapping MemRef offsets. An offset that still names a runtime value becomes the expression `slot_base + member.byte_offset`, which codegen lowers into the tile's runtime address assignment. Both planners (`PYPTO` and `DSA_RP`) build the address through `MakeAbsoluteMemRefAddress`.

Backends can override these defaults by supplying a custom `MemoryAllocatorPolicy` via `Backend::CreateMemoryAllocatorPolicy()`. See [Allocation Policy](#allocation-policy) below.

## Example

### Before (after the selected reuse analysis)

```python
# SeqStmts [
mem_vec_0: Ptr = tile.alloc(Vec, 16384)
mem_vec_1: Ptr = tile.alloc(Vec, 16384)
tile_a: Tile[[64, 64], FP32, MemRef(mem_vec_0, -1, 16384)] = tile.load(...)
tile_b: Tile[[64, 64], FP32, MemRef(mem_vec_1, -1, 16384)] = tile.add(tile_a, ...)
# ]
```

### After (addresses assigned)

```python
# SeqStmts [
mem_vec_0: Ptr = tile.alloc(Vec, 16384)  # unchanged declaration
mem_vec_1: Ptr = tile.alloc(Vec, 16384)  # unchanged declaration
tile_a: Tile[[64, 64], FP32, MemRef(mem_vec_0, 0, 16384)] = tile.load(...)
tile_b: Tile[[64, 64], FP32, MemRef(mem_vec_1, 16384, 16384)] = tile.add(tile_a, ...)
# ]
```

### Multiple Memory Spaces

```python
# Before:
mem_vec_0: Ptr = tile.alloc(Vec, 2048)
mem_left_1: Ptr = tile.alloc(Left, 2048)
mem_right_2: Ptr = tile.alloc(Right, 2048)
mem_acc_3: Ptr = tile.alloc(Acc, 2048)

# After (each space starts from addr=0):
tile_vec: Tile[..., MemRef(mem_vec_0, 0, 2048)] = ...
tile_left: Tile[..., MemRef(mem_left_1, 0, 2048)] = ...
tile_right: Tile[..., MemRef(mem_right_2, 0, 2048)] = ...
tile_acc: Tile[..., MemRef(mem_acc_3, 0, 2048)] = ...
```

## Implementation

**Header**: `include/pypto/ir/transforms/passes.h`

```cpp
Pass AllocateMemoryAddr();
```

**Implementation**: `src/ir/transforms/allocate_memory_addr_pass.cpp`

- `memref_collectors::CollectMemRefsWithSpace` collects unique MemRefs and their
  memory spaces for address assignment. During PTO codegen, `PrepareTileStorage`
  records the resulting tile storage in a `TileStoragePlan`.
- `AllocateMemoryAddresses` assigns sequential aligned addresses per memory space using a `MemoryAllocatorPolicy`
- `dsa_adapter::BuildDsaAllocationPlan` derives conservative lifetimes and
  mandatory separations in `src/ir/transforms/dsa/allocation_plan.cpp`
- `reuse_access::AccessAnalysis` collects operand effects, physical byte ranges
  and control paths for one function. It finalizes the execution order before
  any rule queries it. Add operation semantics in `reuse_access_contracts.cpp`
  and view or byte-range proofs in `reuse_footprint.cpp`.
- Whole-root capabilities separate general reuse from exact forward transfers.
  A descriptor can affect the ordering graph without reading payload bytes.
  Store handoffs share the allocation index, execution analysis, caller
  provenance and physical byte-window proofs.
- `testing.explain_dsa_reuse_penalties_batch` collects requested roots and runs
  recognition once per batch. Results preserve request order and pair-local
  operand indices. All entries share the function's production edge list.
- `BuildFrontiers` checks candidate predecessors and successors pairwise. A direct consumer
  can establish order for another alias even when the original writer cannot.
  Dropping intermediate predecessors would lose this proof. Whole-allocation
  proofs compose in the same resource order. Allocations using only
  ordinary accesses keep their original order so a newly proved operation
  on another root cannot displace their endpoints. Byte-range evidence
  qualifies each direction separately without certifying a whole allocation.
  Scalar control arguments leave compute resources unchanged. Only element
  reads and writes transfer tile data to or from a scalar.
  A dependency through an optional body cannot establish completion outside
  that body. For an exhaustive conditional without early exits, each resource
  inherits only the completion facts common to its two arm exits. A child
  reload can import a dominating store after matching the returned GM
  value and window. An unrelated load or a bypass cannot supply that proof.
  Whole-root and directional retirement share the same ordering query.
  Directional witnesses additionally require positive byte and path evidence. Whole-root handoffs
  survive unknown guards. They are excluded if bounded execution proves
  no common path or an all-pipe fence on every such path. Loop entry, both
  guards and fences use the same Boolean assignment. A backedge needs two
  possible visits, which may be nonadjacent. A fence in an intervening
  iteration also completes the transfer, even if neither endpoint runs then.
  The control index caches definite and possible execution masks per statement
  for up to four referenced Boolean parameters and eight visits. It summarizes
  intervals of at most 32 all-pipe fences. The index admits at most 65,536
  scenarios and 524,288 guard nodes per function. Supplemental guard
  witnesses use the remaining budget after frontier queries, at most 32,768 units per
  dynamic scope and 24 per expression. The MAT refill search allows 262,144 units per
  function and 32,768 per scope, with up to 4,096 per trial and 384 per
  expression. Searches skip further tensor samples if no Boolean assignment reads
  a tensor in the current trial. The run search skips transitions above 64 pairs. A bounded
  integer tensor read, integer parameter or block index can provide a positive example for
  a common guard, never a proof of exclusion or completion. On exhaustion
  the pass retains hard constraints and declines unproved opportunities.
  A root without a lifetime-compatible partner in its pool needs no
  frontier. For each remaining root the pass reserves work in interval
  order, using the larger eligible whole-root or directional access count
  `n`. The limits are 128 accesses per root, 262,144 summed `n²` units and
  4,194,304 summed cross-root products per function. These bound frontier
  scans and candidate expansion. On exhaustion the pass skips that entire
  frontier, increments `bounded_analysis_fallbacks` and keeps all hard
  constraints. Independent structural rules remain available.
- Directional byte proofs reuse the execution masks for same-visit and
  adjacent-visit handoffs. They qualify a store fragment's terminal bytes
  per visit and Boolean assignment before candidate enumeration. Possible
  fences block positive proofs. Fence ranges and intervening accesses are
  still checked against the two sites of the proposed handoff. Reservations
  in allocation order bound local cache construction and cross-root scan
  work to 524,288 and 8,388,608 units per function, respectively. A failed
  reservation discards the affected proof in full. Additional overwrite
  records use residual reservations after the incumbent roots, including
  partners later in allocation order. An extension that exceeds the endpoint
  limit leaves already accepted evidence intact.
- `EnumerateCandidates` sends indexed and exhaustive candidates through
  `FindPairHandoff`. Pair rules, accumulator FIX handoffs and
  dynamic loop stores submit unpriced evidence in that order. Additional
  overwrite witnesses use the same sweep and submit after incumbent rules.
  `ReusePenaltyPolicy` excludes
  separated pairs and overlapping lifetimes and charges the first eligible
  witness once per unordered pair. Reversing a pair swaps both sides of
  each byte window together. The pair explanation lists `activations`
  for the accepted proof. Each entry identifies the old and new operand
  occurrences, their iteration relation and an optional byte window in
  execution order. Distinct sites can activate at identical offsets.
  The policy deduplicates paired alternatives in interval order and
  charges their union once. A whole-root directional witness subsumes all
  windows for placement. The offline catalogue keeps the other directional
  sites because they can be active on different paths.
- The adapter retains all pipeline separations in the strict attempt.
  During fallback, `PricePipelineRelaxation` adds one unit for each
  eligible demoted stage relation. A terminal physical use of private
  vector scratch adds one unit when an independent prefetch can issue on
  the next visit under the same recurring predicate. The stage
  relation alone cannot earn that unit. The policy preserves all strict
  penalties and paired byte windows.
- `dsa_adapter::BuildProblem` derives the narrow in-memory DSA-RP model
- `dsa::CanonicalGreedySolver` searches capacity-fitting placements and
  `dsa::ValidateSolution` independently checks the result
- `MemRefUpdateMutator` updates MemRefs in variable and expression types and
  rewrites resolved `system.reserve_buffer` bases in one traversal; `tile.alloc`
  remains a pointer-and-size declaration

**Python binding**: `python/bindings/modules/passes.cpp`

```cpp
passes.def("allocate_memory_addr", &pass::AllocateMemoryAddr,
           "Allocates real memory addresses for existing alloc operations.");
```

**Tests**:
`tests/ut/ir/transforms/test_allocate_memory_addr_pass.py`,
`tests/ut/ir/transforms/test_dsa_reuse_penalty_recognizer.py`, and
`tests/ut/cpp/dsa_reuse_penalty_solver_test.cpp`

- Tests address allocation with 32-byte alignment
- Tests multiple MemRef allocations
- Tests empty function (no tiles)
- Tests alloc statements are prepended to the function body's top-level `SeqStmts`
- Tests raw pointer uniqueness for MemRef deduplication
- Tests default policy behavior without a backend configured
- Tests the capacity diagnostic attributes reserved cross-core pipe bytes (see below)
- Tests DSA-RP geometry, capacity, hard constraints, penalty activation,
  deterministic canonical-greedy placement, and independent validation
- Tests exact pre-solver recognized-edge sets as well as their final placement geometry
- Characterizes that canonical-greedy `kNoFit` is a bounded-search result, not an infeasibility proof

## Allocation Policy

The pass delegates placement decisions to a `MemoryAllocatorPolicy` interface (`include/pypto/ir/memory_allocator_policy.h`), making the allocation strategy extensible without modifying the pass itself.

### Interface

```cpp
class MemoryAllocatorPolicy {
 public:
  virtual ~MemoryAllocatorPolicy() = default;
  virtual bool ShouldAllocate(MemorySpace space) const = 0;
  virtual uint64_t AlignAddress(uint64_t addr, MemorySpace space) const = 0;
  virtual void OrderMemRefs(std::vector<MemRefPtr>& refs) const = 0;
};
```

| Method | Purpose | Default behavior |
| ------ | ------- | ---------------- |
| `ShouldAllocate` | Filter which memory spaces receive addresses | Skip DDR; allocate all on-chip spaces |
| `AlignAddress` | Align a raw address for a given space | 32-byte alignment |
| `OrderMemRefs` | Sort MemRefs within a space before allocation | Ascending by `MemRef::name_hint_` |

### Default policy

`DefaultMemoryAllocatorPolicy` preserves the original hard-coded behavior (skip DDR, 32-byte alignment, sort by name).

### Backend override

When a backend is configured (`BackendConfig::IsConfigured()`), the pass calls `Backend::CreateMemoryAllocatorPolicy()` to obtain the policy. The default `Backend` implementation returns `DefaultMemoryAllocatorPolicy`. Custom backends can override this virtual method to provide different alignment rules, ordering, or space filtering:

```cpp
class MyBackend : public Backend {
 public:
  MemoryAllocatorPolicyPtr CreateMemoryAllocatorPolicy() const override {
    return std::make_unique<MyCustomPolicy>();
  }
};
```

When no backend is configured (e.g., in unit tests), the pass falls back to `DefaultMemoryAllocatorPolicy` automatically.

## Capacity verification

Capacity is checked in two places: `AllocateMemoryAddresses`' own in-pass `CHECK`, which owns the only exact footprint (it counts a declared allocation's unbound slots and does not need every tile address to be constant), and the `AllocatedMemoryAddr` property verifier, which tracks the high-water mark (`addr + size`) per memory space. Both compare against `Backend::GetMemSize(space)`, and both emit the note below — which of them a compile hits depends on configuration, so the wording is shared (`ReservedBytesNote`) rather than living in one of them.

Because `system.reserve_buffer` reserves a leading window that every tile is then allocated *above*, its bytes are counted in the high-water mark but are **not** a MemRef — they are invisible in the per-tile accounting an author can inspect. When the overflowing space is the one that pays for a reserve buffer, the diagnostic therefore names that window explicitly. It is stated as the allocation **floor** (`reserved_end_by_space`, the aligned max-END tiles are placed above) rather than as "bytes the buffers occupy": an explicitly based buffer or an alignment gap makes the floor exceed the summed buffer sizes, and the floor is what the overflow was charged.

```text
Function 'qk_pv_aic': Mat buffer usage (1064960 bytes) exceeds platform limit (524288 bytes).
The first 1048576 bytes of that space are reserved by system.reserve_buffer, so tiles
are allocated above them — this is the cross-core pipe ring. Lower its depth with
optimizations=[pl.cross_core_slot(slot_num=N)] on the enclosing pl.at(...), or shrink the
tile that crosses the cube/vector boundary
```

The ring is `slot_size x slot_num` bytes, built by `BuildAutomaticPipeSetup` (`src/ir/transforms/utils/cross_core_pipe.cpp`) — `slot_size` is the FULL tile the consuming core pops, and `slot_num` defaults to `kDefaultAutoPipeSlotNum` (2, in every direction). That policy number is deliberately kept out of the message so it cannot go stale; the byte count it reports is read from the same `ResolveReserveBufferBases` result the allocator used as its floor. The ring lives in the **consuming** core's memory — Mat/L1 for V2C (`pl.aic_gather`), Vec/UB for C2V (`pl.aiv_shard`) — so the note is emitted only for the space that `GetReserveBufferMemorySpace` maps the function to. Two things are scoped deliberately: a Vec overflow in a function whose reserve buffer is in Mat gets the bare message, and the `pl.cross_core_slot` remediation is appended only when a buffer is actually one of the pipe rings. That is an **exact** name match, not a suffix test: `BuildPipeBufferName` is re-applied to this function's own kernel name (`<kernel>_aic` / `<kernel>_aiv` -> `<kernel>_v2c_slot_buffer`), because `pl.reserve_buffer` takes an arbitrary name and a hand-authored `scratch_v2c_slot_buffer` must not be pointed at a knob that cannot resize it. A hand-authored `pl.reserve_buffer` still gets its bytes attributed, but is not pointed at a knob that cannot shrink it.

The ring depth is deliberately **not** auto-capped to fit: depth is the cross-core pipelining depth, so silently shrinking it would turn a loud compile error into a quiet throughput regression.
