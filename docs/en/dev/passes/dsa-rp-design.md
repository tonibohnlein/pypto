# DSA-RP design

Dynamic storage allocation with reuse penalties (DSA-RP) assigns on-chip
addresses to tiles. Two buffers whose lifetimes do not overlap can often
share bytes. If that reuse forces one hardware pipe to wait for another,
the planner prefers a separate range when capacity permits.

## Where DSA-RP runs

Select `MemoryPlanner.DSA_RP` at compilation to run DSA-RP inside
[AllocateMemoryAddr](47-allocate_memory_addr.md). The pass handles InCore
functions. A kernel marked `ptoas_plan_memory` delegates placement to PTOAS
even if the rest of the program uses DSA-RP.

1. [InitMemRef](44-init_memref.md) introduces allocation bases and MemRefs.
2. [MaterializeSemanticAliases](45-materialize_semantic_aliases.md) gives
   values that must share storage a common allocation. Independent allocations
   keep their identities. DSA-RP skips [MemoryReuse](46-memory_reuse.md) so
   it can decide which of those allocations should share bytes.
3. `AllocateMemoryAddr` resolves reservations, builds and solves the problems,
   then writes the addresses back to the IR. Downstream PTOAS handles
   synchronization between accesses to overlapping physical ranges.

Each eligible memory space in a function has its own capacity and address
range. A retry in Right affects only Right. The IR adapter translates
space-specific requirements into sizes, alignments, reservations and
constraints. The solver receives no memory-space ID and returns byte
offsets keyed by local buffer ID.

## Building the problems

First, the pass resolves `system.reserve_buffer`. The aligned maximum
reservation end sets the first available address, including any gaps.
The pass checks this prefix against known capacity limits even in spaces
with no tiles. It excludes Mat bases already reserved for cross-core pipes.

1. `BuildDsaAllocationPlan` collects allocation identities, lifetimes and
   separation requirements once for the function. Views sharing an allocation
   base contribute to a single buffer covering the required storage.
2. `BuildProblems` groups eligible allocations by space, skipping DDR and
   spaces excluded by the allocation policy. It assigns local buffer IDs
   and records each buffer's byte size, alignment and lifetime. The IR adapter
   maps each local ID to a representative tile for diagnostics and uses its
   allocation base for writeback.
3. The adapter checks both endpoints of each relation before looking up local
   IDs. Only pairs within the same instance enter its constraints or penalties.
   The hard constraints must ensure correctness even with no penalty pairs.

When the target supplies no capacity limit, the
adapter uses the prefix plus the sum of individually aligned buffer sizes.
Each buffer uses the stricter of the allocation policy's alignment and any
MX FP8 operand alignment.

### Example

Suppose one function has the following storage after alias analysis.

| Space | Storage | Local buffer IDs |
| ----- | ------- | ---------------- |
| Left | Allocation A, a view of A, and allocation B | A → 0, B → 1 |
| Right | Allocations C, D and E | C → 0, D → 1, E → 2 |
| Mat | A reserved prefix only | None |

The builder produces **two instances**. The view uses A's placement plus
its relative offset. Left buffer 0 and Right buffer 0 may both start at
byte 0 because their addresses belong to different spaces.

## Deciding which buffers may overlap

For statement `p`, the adapter places reads at time `2p` and writes at
`2p + 1`. A buffer's half-open lifetime starts at its definition's write
and ends just after its final read, with a minimum duration of one tick.
An input read for the last time at `p` can therefore share an address
with an output written at `p` if the operation permits it.

| Source of separation | Effect on placement |
| -------------------- | ------------------- |
| Overlapping lifetimes | The buffers must occupy disjoint byte ranges. |
| Declared `pl.MemRef` | Reserve the entire declaration, including unused slots. Other allocation bases cannot share it. |
| Operand rules and backend hazards | Keep forbidden aliases apart, including protected workspaces. |
| Different stages of one pipeline group | Request disjoint ranges and record every group that owns the pair. |

The shared [declared storage checks](46-memory_reuse.md) also track reads
through views and control-flow results within a single allocation.
[LowerPipelineLoops](33-lower_pipeline_loops.md) assigns distinct group IDs
to nested pipelines in independent main and tail regions. A pair can have
several separation reasons. Only pipeline intent can be relaxed.

## Pricing legal reuse

With a configured backend, `RecognizeReusePenalties` maps executable accesses
to hardware pipes. It requires full-allocation accesses on one structured
control-flow path and an unambiguous initial write. Unknown accesses, partial
views or ambiguous routes prevent recognition for that allocation.

For lifetime-compatible buffers on the same path, the recognizer compares
the earlier buffer's last access on each pipe with the later buffer's first
write. Different pipes can introduce a write-after-read or write-after-write
dependency. Inside a loop it also checks the reverse handoff across the
backedge. Each recognized pair gets one unit of cost if the buffers
overlap in the chosen placement. For a pair separated
only by pipeline intent, it records hazard evidence for diagnostics without
adding an ordinary penalty. Without a backend, the adapter skips recognition.

For example, suppose Vec has 12 KiB, including a 4 KiB reserved prefix.
Two 4 KiB buffers have disjoint lifetimes, no separation and one recognized
reuse edge. First fit puts both at 4 KiB for a cost of 1. Placing the second
at 8 KiB reduces the cost to 0. With only 8 KiB total, sharing at 4 KiB
remains legal and costs 1.

The adapter emits whole-buffer penalties. The C++ solver also accepts
pairs of byte windows relative to the two bases. A penalty record contributes
its weight once if any of its window pairs overlap. Separate records add.

## Strict placement and full relaxation

`SolveWithPipelineIntent` starts with all requested pipeline separations hard.
A pair is eligible for relaxation only when pipeline intent is its sole reason
for separation and its lifetimes are disjoint. Declared storage, semantic
no-alias rules, target correctness requirements and lifetime conflicts stay hard.

Each call to `Solve` runs `FindCapacityConflict` once before trying any
placement order. It greedily builds a clique of mutually conflicting
buffers, visiting larger sizes first, then higher conflict
counts, then lower IDs. A sum **strictly above** the unreserved capacity proves
infeasibility (`kNoFit`). Otherwise the solver tries placement. The bound can
miss a larger clique, alignment costs or fragmentation.

A capacity proof returns the conflicting buffer IDs immediately. If the
bound is inconclusive and all placement orders fail, `kHeuristicMiss`
leaves feasibility unresolved.

| Strict result | Eligible pipeline pairs | Action |
| ------------- | ----------------------- | ------ |
| `kFeasible` | Any | Use the strict placement |
| `kNoFit` or `kHeuristicMiss` | None | Report the strict failure |
| `kNoFit` or `kHeuristicMiss` | One or more | Relax all eligible pairs and call `Solve` once more |

The relaxed problem retains ordinary penalties and byte windows. It gets
a fresh capacity check and its result is final for this space. The compiler
reports only the final attempt's witness. A strict proof can depend on
pipeline separations that the retry removed. If that retry ends in a
heuristic miss, the compiler reports unresolved feasibility without a witness.

### Example with 128 KiB available in each space

Each row assumes that pipeline intent separates every pair, with no
other constraints beyond lifetime conflicts and capacity.
The check stops at the first sum above 128 KiB.

| Buffers | Strict bound | Bound after relaxation | Next action |
| ------- | ------------ | ---------------------- | ----------- |
| Left, two 64 KiB buffers with disjoint lifetimes | 128 KiB | Skipped | Try strict placement |
| Right, three 64 KiB buffers with disjoint lifetimes | 192 KiB | 64 KiB | Try relaxed placement |
| Right, two co-live 80 KiB buffers and a third 32 KiB buffer live later | 160 KiB | 160 KiB | Compiler error |

The last row is an alternative Right instance. Relaxing the pipeline can
allow the third buffer to reuse storage, but the two live buffers alone
already exceed capacity.

## Choosing a placement

For each buffer, the solver excludes starting addresses that would overlap
reservations or already placed hard conflicts. To minimize incremental cost,
it considers zero, the ends of forbidden ranges and penalty boundaries,
rounding candidates up to the buffer's alignment. It rejects illegal
candidates and chooses the lowest address among those with minimum cost.

The default search tries up to eight deterministic placements and four
shuffles with seed 0 on each problem. It skips run 6 for uniform alignments.

| Run | Buffer order | Address selection |
| --- | ------------ | ----------------- |
| 1 | Largest size first | First fit, the lowest legal aligned address |
| 2 | Largest size first | Lowest incremental penalty |
| 3 | Earliest lifetime start first | Lowest incremental penalty |
| 4 | Highest total incident penalty weight first | Lowest incremental penalty |
| 5 | Largest size first | Best fit |
| 6 | Strictest alignment first | First fit |
| 7 | Highest hard-conflict pressure first | First fit |
| 8 | Highest hard-conflict pressure first | Lowest incremental penalty |
| 9–12 | Four successive shuffles of order 4 with a fixed seed | Lowest incremental penalty |

Pressure is the sum of the sizes of distinct buffers that must stay
disjoint from the current buffer. The solver recomputes it after relaxation.
Run 3 breaks ties by increasing ID. Runs 4 and 6–8 break ties by decreasing size, then increasing buffer ID.
Size order breaks ties by lifetime start, then ID. Best fit chooses the
earliest aligned base in each legal run of starting addresses and minimizes
the slack to the last legal base in that run. Address ties favor lower offsets.

Without effective penalties, minimum incremental penalty reduces to first fit.
Skip duplicate permutations within each effective address rule. A duplicate
shuffle still consumes a draw. Validate every complete placement and score
it against the active penalties, including first fit and best fit. Keep the
first minimum and stop at zero cost.
Invalid placements raise an internal compiler error.

The C++ argument `relaxed_pipeline_weight` defaults to 10. A released pair
contributes that weight once on overlap, even with multiple group owners.
The recognizer assigns weight 1 to each ordinary reuse edge. One pipeline
overlap therefore ties ten ordinary overlaps and costs less than eleven.

Consider two successive groups in 64 KiB of Right memory. The first uses
two 48 KiB operands and the second uses two 16 KiB operands. The retry
releases both pairs. The larger operands must overlap. The smaller operands can stay disjoint,
giving one pipeline overlap and a pipeline cost of 10. `PH-DSA-001` reports
one overlap out of two released pairs and lists both groups.

### When the capacity check is inconclusive

In a synthetic solver test, five one-byte buffers have disjoint lifetimes.
Five pipeline separations form a cycle with a two-byte clique bound.
Two addresses cannot satisfy the cycle because the
last buffer must differ from both its neighbors. The strict heuristics report
a miss. Releasing all five pairs permits a placement with one overlap and
cost 10.

If the cycle edges are mandatory, the miss is terminal even when the adapter
relaxes a separate eligible pair. A miss can also occur on a feasible input
when every attempted order gets stuck.

## Validation, diagnostics and writeback

`SolveDsaSpace` revalidates the selected result against the strict or relaxed
problem that produced it. Every buffer must have an aligned, in-bounds
address outside reservations. Hard conflicts must remain disjoint.

- A final `kNoFit` error identifies the conflicting tiles and reports the
  minimum shortfall. A final `kHeuristicMiss` reports unresolved feasibility.
- A successful retry emits `PH-DSA-001` only if released pairs actually
  overlap. It reports the strict result, overlap and hazard counts, and
  all groups that owned released pairs in that space.

The adapter maps local IDs back to allocation bases. After all spaces
succeed, shared writeback replaces each MemRef with one at
`base address + relative byte offset`. It preserves symbolic offsets and
slot metadata, updates call attributes and resolves automatic reservation
bases. DSA-RP then strips pipeline membership and origin tags and removes
unused allocations. The `AllocatedMemoryAddr` verifier checks assigned
addresses and compares the larger of the reservation end and the highest
static tile end with the known space limit.

Distinct allocation bases can now refer to overlapping bytes. PTOAS
`InsertSync` must account for physical overlap across bases. See the
[toolchain requirement](47-allocate_memory_addr.md#dsa-rp-policy).

## Cost of the search

For `B` buffers in one space, the explicit conflict and penalty graphs can
contain quadratically many pairs. With `W` paired windows, a bounded number of
reservations and at most `R` placement orders, one solve takes
`O(R × (B² + W) log(B + W))` time. The default caps `R` at 12. Relaxation
can add one more solve in that space.
