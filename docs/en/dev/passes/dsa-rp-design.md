# DSA-RP design

## Design principles

### 1. One independent instance per function and eligible memory space

[AllocateMemoryAddr](47-allocate_memory_addr.md) builds one placement problem
for each on-chip memory space with allocations to place in a function.
Each space has its own address range and capacity. A retry in Right affects
only Right.

### 2. A memory-space-agnostic solver

The IR adapter translates space-specific requirements into sizes, alignments,
reservations and constraints. The solver receives no memory-space ID. It
returns byte offsets keyed by local buffer ID.

## Building the problems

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

Before building any instances, the pass checks reserved prefixes against
known capacity limits. A space with only a reservation needs this check
even though it has no placement problem.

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

## Strict placement and full relaxation

`SolveWithPipelineIntent` starts with all requested pipeline separations hard.
A pair is eligible for relaxation only when pipeline intent is its sole reason
for separation and its lifetimes are disjoint. Declared storage, semantic
no-alias rules, target correctness requirements and lifetime conflicts stay hard.

Each attempt calls `FindCapacityConflict` once. It greedily builds a clique of
mutually conflicting buffers, visiting larger sizes first, then higher conflict
counts, then lower IDs. A sum **strictly above** the unreserved capacity proves
infeasibility (`kNoFit`). Otherwise the solver tries placement. The bound can
miss a larger clique, alignment costs or fragmentation.

Each space starts with a strict call to `Solve`. A capacity proof returns
`kNoFit` with the conflicting buffer IDs and zero placement attempts. If
every applicable attempt fails, `kHeuristicMiss` leaves feasibility unresolved.

| Strict result | Eligible pipeline pairs | Action |
| --- | --- | --- |
| `kFeasible` | Any | Use the strict placement |
| `kNoFit` or `kHeuristicMiss` | None | Report the strict failure |
| `kNoFit` or `kHeuristicMiss` | One or more | Relax all eligible pairs and call `Solve` once more |

The relaxed problem retains ordinary penalties and byte windows. It gets
a fresh capacity check and its result is final for this space. The compiler
reports only the final attempt's witness. A strict proof can depend on
pipeline separations that the retry removed. If that retry ends in a
heuristic miss, the compiler reports unresolved feasibility without a witness.

### Example with 128 KiB available in each space

Each row assumes every pair must be disjoint in the strict attempt.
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

Pressure is the sum of the sizes of distinct hard neighbors, including
co-live buffers and explicit separations. Recompute it after relaxation.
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
