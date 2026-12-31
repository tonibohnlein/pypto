# Operation and storage access for DSA-RP

**Design proposal.** The current [allocator](47-allocate_memory_addr.md) recognizes
whole-allocation handoffs. The proposed recognizer asks one additional question.

**If two legally reusable allocations share bytes, which operations may have
to wait for each other that could otherwise overlap?**

## Start with the difference in ordering

Consider two Vec buffers A and C with disjoint logical lifetimes. The vector
pipe reads A while a DMA engine could start filling C. In this example the
first read and the refill touch their entire respective allocations.

```text
A = load(x)
B = cast(A)           // final vector read of A
C = load(y, row)      // first DMA write of C
use(B, C)
```

| Situation | What sharing A and C changes |
| --- | --- |
| Independent load, overlapping bytes | The refill must wait for the read to finish. This adds a write-after-read hazard. |
| Independent load, disjoint bytes | No conflict between these accesses. |
| A full completion barrier between the calls | The required order already holds. |
| `row` needs a scalar read of the value just written to B | If the dependency proves completion, the load already waits. |
| `row` comes from an unrelated tile | That dependency alone leaves the original hazard possible. |

The dependency and barrier controls come from `test_vector_read_before_refill` in the production
reference (`a4bbcf94`, `tests/ut/ir/transforms/test_dsa_execution.py`).
The same access descriptions can lead to different decisions. Added
ordering can reduce pipeline overlap. The actual stall and its duration
depend on scheduling and timing. PTOAS still owns synchronization.

## Two queries, one access record

At `5d2ba7a5`, the collector in `src/ir/transforms/dsa/reuse_penalty_recognizer.cpp`
first looked up allocation intervals. Calls without mapped operands were
dropped, losing information about GM and ordering sites. The new
`CollectOperationSites` describes each site before looking up intervals.
The whole-buffer recognizer projects those records onto the allocations
it knows about. The physical query consumes the same records in the
private testing interface. Penalty selection still uses the existing
whole-buffer checks. This sketch shows how the two queries fit together.

```cpp
auto sites = CollectOperationSites(func, backend);
const auto root_extents = IndexAllocationExtents(plan);
FootprintAnalysis footprints(backend, func, sites, root_extents);

// One slot of this site, under facts supplied for this visit
const auto& site = sites[site_index];
auto access = footprints.Describe(site, site.effects.slots[slot_index], direction, visit);
```

### 1. Which operands does this operation access?

**Given one operation as it will be lowered, which data does it consume
or modify, and on which execution resource?** Answer once per static
site. The input is the actual call with its arguments, attributes and
result bindings, the active backend and the function's selected lowering.
No allocation pair, placement, loop visit or predecessor state is needed.

#### Minimum answers

| Question | What the caller needs |
| --- | --- |
| Which occurrence? | An argument index or result slot, including a tuple field, at this site. Keep both occurrences in `tile.add(x, x)` even when their storage coincides. |
| What role does it play? | Distinguish payload, workspace and descriptor-only use. Preserve scalar inputs, indices, shapes and conditions as references to the original IR. |
| What happens to the data? | Read, write, both, no payload access or unknown. Keep a condition on an effect when necessary. A write says nothing about how many bytes it covers. |
| What does the result name? | Distinguish a computed result, a declaration, a view and a result tied to an argument. Count a tied update once. |
| How does it execute? | Retain the exact issue pipe when known. Preserve an explicit wait and its scope even when it touches no placed buffer. A pipe alone proves neither one hardware issue nor completion. |

#### One answer per site

`WalkExecutionControl` in `src/ir/transforms/dsa/execution_control.cpp`
numbers calls and submissions in lexical order, including unreachable
code. It can build the graph and report occurrences in one traversal.
`BuildExecutionControl` builds the graph alone without a backend.
`operation_effects.cpp` resolves tuple fields after the walk and describes
each site using its original operation and optional SSA result.
A tied field also retains its binding and argument index for
lookup, with both directions set to `Never` on the field. Its argument
owns the update. Each `SlotEffects` record in `operation_effects.h`
identifies an argument or result field by position and retains its role,
binding and two directions. `OperationEffects` records the slots, optional
pipe, ordering, possible unlisted effects and original registry evidence.
Scalar values, attributes, view provenance and synchronization operands
remain available through the original IR.

Each direction has four possible states. `Never` rules it out.
`Always` means the selected contract specifies that direction whenever
the call executes. `If(expr, sense)` refers to an existing IR condition
and the value that enables the effect. `Unknown` leaves that direction
unresolved. Default both directions to `Unknown`. These states alone
establish neither a nonempty byte range nor a completion time.

For `out = tile.matmul_acc(acc, lhs, rhs, p)` the query returns the following facts.

| Slot | Role | Read | Write |
| --- | --- | --- | --- |
| Argument 0, acc | Payload | `If(p, false)` | `Always` |
| Argument 1, lhs | Payload | `Always` | `Never` |
| Argument 2, rhs | Payload | `Always` | `Never` |

The result names argument 0. No second write is recorded. Binding `p` to
true removes only the old accumulator read. For the footprint query an
access ID selects a site, a slot and one direction. Project these on demand
to avoid storing a second list of reads and writes.

For example, consider an earlier write to another buffer that could
share the accumulator's bytes. Initialization rules out a read-after-write
hazard on the old accumulator value. The write-after-write candidate
remains. Whether it forces a new wait still depends on byte overlap and
existing ordering.

The flag `may_have_unlisted_effects` covers effects outside the listed
slots, including hidden runtime state and storage passed through function
parameters. A listed slot can have an `Unknown` direction even when the
flag is false. For example, a wide `tile.row_sum` has an explicit scratch
slot with unresolved use. An empty list with the flag false establishes
no data access. Opaque calls and unmodelled `Submit` sites keep the flag
true. Preserve known facts even if the pipe is unknown.

The execution analysis needs separate evidence for the issue that starts
each access, when each result becomes available to a consumer and when
each operand's storage can be reused. For example, `tile.addc` lowers in
two steps with a late carry read. Its input directions remain known even
when the steps finish at different times. An SSA use identifies a value's
source. Only a proven dependency can turn that lineage into a wait, and
the wait covers only the effects guaranteed to finish before that use.

`Ordering` is separate from the data effects. Use `None` for a known
ordinary site, `Explicit` for a recognized ordering operation with scope
on the original call, and `Unknown` when ordering is unresolved. The
recognizer cannot infer independence through an unresolved ordering site.

For an asynchronous distributed transfer the session slot describes
mutable queue state. Its read and write belong to the handle and do
not denote storage bytes. The original operation preserves the session
and event expressions. A separate workspace slot describes any explicit
scratch tile. Transfer ordering remains unknown until the protocol
establishes release. For a flag, the original call retains the core,
pipes and static or dynamic event ID. The collector does not match the
signal to a wait.

All six distributed transfers retain possible unlisted effects.
A peer view can read a communication context. On Ascend950, a PUT can
also write a descriptor through the hidden GM parameter
`__urma_scatter_scratch`. This storage has no call slot. The collector
keeps the explicit operand directions and ties, with `Unknown` ordering.
`pld.system.make_session` can read an opaque context and has unresolved
ordering. A blocking `pld.system.wait_event` can poll a completion queue
and explicitly orders the caller. Both retain possible unlisted effects.
`pld.system.defer_wait_event` hands completion to the task. Its local
ordering stays unknown.

The operation query owns no byte arithmetic. For `tile.extract`, identify
the source read, the destination write and any scale operand. Leave the
row, column and shape expressions attached to the call for the footprint
query. A dynamic row can make the source bytes unknown while the destination
write remains known. The [recognizer](dsa-rp-recognition-principles.md)
decides which visits occur, which accesses have completed and whether
sharing would introduce a wait.

#### What PyPTO already provides

Reuse [operator effects](../ir/10-operator-effects.md) and existing alias
helpers. The following contracts answer different parts of the question
in the redesign baseline.

| Existing source | Use and limit |
| --- | --- |
| `OpRegistryEntry::GetExecutionMemoryAccessEvidence()` in `include/pypto/ir/op_registry.h` | `NoAccess` covers declarations and zero-copy views. `Functional` supplies the usual tile reads and result writes, subject to explicit argument effects and result ties. `Unknown` needs additional evidence. None establishes byte coverage. |
| `GetArgEffect(i, kwargs)` and `HasDeclaredArgEffect(i)` | Use actual keyword arguments and distinguish defaults from declarations. The default `Read` alone cannot distinguish a consumed tile from a shape descriptor. |
| `ResultAliasedArgIndex`, `TupleResultAliasOperands` and `IsBufferAliasingViewOp` in `src/ir/transforms/utils/` | Reuse the declared ties and view relationships. Keep the existing semantic aliases in the IR. Sharing an input's memory space alone does not establish a tie. |
| `IsWorkspaceArg`, `GetLaneInvariantArgKind` and `Backend::PlanOpScratch` | These describe declared workspace, splitting semantics and compiler scratch planning respectively. Check the selected lowering for actual scratch use and access direction. |
| `Backend::TryInferPipe` in `src/backend/common/backend.cpp` | A registered `f_infer_pipe` callback returns an optional exact pipe. Its `nullopt` is authoritative. Only calls without a callback reach the common PTO rules. The separate `InferPipe` query can fall back to a guess. |
| `GetBufferArgEffect` and `GetBufferResultSpec` | Buffer IR already separates data from metadata and records result ownership. In the Ascend pipeline, `AllocateMemoryAddr` runs after function selection and before [LowerTileToBuffer](59-lower_tile_to_buffer.md). Use the selected recipe while examining Tile IR. Buffer operand indices can differ. |

#### Where a call needs refinement

Use the ordinary registry path for simple cases. Add a narrow rule only
for a distinction the current contract cannot express. Keep target-dependent
decisions with the backend or its lowering recipe. Avoid a second operator
registry in the recognizer.

| Call | Existing evidence | Required local answer |
| --- | --- | --- |
| `tile.add(a, b)` | `Functional`, both argument reads are defaults | Read both tiles and write the result. The functional declaration justifies the defaults. |
| `tile.create` and zero-copy `tile.slice` | Both are `NoAccess` | The first declares storage. The second preserves a view of its source. Neither initializes payload. |
| `tile.col_expand(target, col)` | Both arguments default to `Read`. The Ascend Tile emitter uses operand 1. | Use target for shape, read col and write the result. Retain the col read even if it is a view of target. |
| `tile.row_sum(x, tmp)` | Argument 0 declares a read. Argument 1 is marked lane-invariant scratch. | Read x and write the result. Report the actual scratch effects if supported, no scratch access if proven unused, otherwise unknown for tmp. |
| `tile.tmov_x2zz(src, tmp)` | `Functional` with an explicit `Write` on argument 1 | On its supported target, read src and write tmp and the result. A workspace need not be read. |
| `tile.store(src, offsets, dst)` | Argument 2 has a keyword-dependent effect and the result names argument 2. | Read src and write the GM destination once. An atomic update also reads dst. Keep offsets for the footprint query. |
| `tile.matmul_acc(acc, lhs, rhs, init_cond)` | Argument 0 declares `ReadWrite` and the result reuses it. | Read lhs and rhs. Write acc once. Read the old acc only when initialization is disabled. |

For the last row, consider how the selected lowering represents the
accumulator update. On the Ascend Tile path,
`src/backend/ascend/pto_ops_elementwise.cpp` selects an initializing
or accumulating instruction. With an absent or false `init_cond`, report
the old acc read. With true, omit it. For a runtime condition, retain
the original condition and the polarity of the read. The query need
not know which iteration is first. In Buffer IR, `buffer.matmul` and
`buffer.matmul_acc` distinguish a write from a read-write on destination
argument 2. The tied destination in `tile.matmul_acc` is argument 0.

#### Five implementation steps

The steps below describe how the operation collector was separated from
the original whole-buffer recognizer. Source line references to the old
collector use `5d2ba7a5`. The current collector keeps an operation's
registry evidence alongside its refined effects so the existing recognizer
can still require a whole-window proof. A supported role or a known
direction by itself cannot make an operation eligible for a penalty.

Keep one pass-private query in `src/ir/transforms/dsa/`, called once
per site by the collector. Resolve the effective lowering once per
function in the existing `BufferIRFunctionScope` at
`allocate_memory_addr_pass.cpp:536`. Use the same selection for tests
and normal allocation. At this point both paths still contain Tile IR.

| Step | Change | Acceptance check |
| --- | --- | --- |
| 1. Collect generic effects | Split site collection from `RecordCall` in `reuse_penalty_recognizer.cpp:335`. Describe calls before interval lookup. Retain `NoAccess` sites. Apply `Functional` defaults to ordinary payload slots. Keep unresolved sites visible. | `add(x, x)` has two source slots. `create` and `slice` have no data write. A GM operand survives even without a DSA interval. |
| 2. Resolve roles | Use actual signatures and explicit argument effects before applying functional defaults. A blanket `no_arg_writes()` cannot prove an operand consumes data. | Compare `col_expand` and `col_expand_add` with the same operands. Only the latter reads the first tile. Check a write-only temporary on `tmov_x2zz`. |
| 3. Resolve ties and conditions | Keep result field numbers through `ResolveCallResults`. Use result aliases to suppress duplicate writes. Resolve effects with actual keywords and retain runtime guards. | Toggle `atomic` and `init_cond` separately. Project only field 1 of `gather_compare`. Field 0 remains distinct even without a bound variable. Its storage may be unresolved. |
| 4. Apply lowering evidence | Use the selected recipe to map physical operand positions back to the original slots. Keep native facts in a pure backend helper. Translate its answer into slot effects in DSA-RP. | Compare the two row-sum paths below. Check `transpose` too. Tile scratch argument 3 maps to Buffer argument 1 on that recipe. |
| 5. Retain ordering and communication | Collect ordering sites even with no placed operands. Reuse `core_affinity::IsPipeBarrier`. Preserve the source and destination pipes, core and event ID for flags. Keep remote release unresolved without a protocol guarantee. | A `wait_flag` with a dynamic ID survives collection. Hard `syncall` has no workspace. Soft `syncall` has ordering and a GM workspace read and write. |

These steps build one answer. Publish it only after applying all
relevant checks. If evidence conflicts, leave the affected direction
unknown. Apply a default read only when the contract establishes a payload
input. Keep operation-specific logic out of pair enumeration.

**Worked check for scratch.** The Ascend910 default pipeline was checked
with DSA-RP on a 16-row FP32 kernel. It loads x, computes
`total = row_sum(x, tmp)`, divides each row of x by its total and stores
the result. At allocation both paths have two operands at `tile.row_sum`.
The Buffer path later emits three operands at `buffer.row_sum`.
These are compiler observations. They establish the following scratch
directions at allocation for the tested IR.

| Physical columns | Valid columns at load | Tile path | Buffer path |
| --- | --- | --- | --- |
| 32 | 32 | No scratch access | Declared write |
| 80 | 80 | Unknown | Declared write |
| 80 | 32 | Unknown | Declared write |

- **Buffer path.** Reuse `FindLogicalBufferAxisRecipe` and
  `SupportsLogicalBufferAxis` as in `lower_tile_to_buffer_pass.cpp:1559`.
  Source 0 and scratch 1 keep their slots. Destination 2 maps to the
  Tile result. `src/ir/op/buffer_ops/axis.cpp:44` declares scratch data
  write and metadata read. A metadata read gives no evidence that the
  incoming scratch payload was read.
- **Tile path.** The A2/A3 helper in `src/backend/ascend/ascend_tile_access.cpp`
  recovers the narrow case of `QualifyRowScratch` at `a4bbcf94`.
  For supported plain FP16 or FP32 vector reductions, a physical row of
  at most 256 bytes fits one repeat even if the valid mask changes.
  The source read remains. Wider rows need the live valid width of
  operand 0 at the visit. The static query leaves scratch unresolved,
  including when the valid width is dynamic. Production's
  `test_vec_refill_distinguishes_workspace_from_payload` distinguishes
  the fully valid 80-column case with additional execution evidence.

**Workspace contents and physical use.** A workspace read describes
consumption of the incoming contents. An instruction can write its own
intermediate values and read them back without consuming those contents.
For 2 × 80 FP32 row sum, 80 valid columns write scratch bytes `[0, 256)`
and `[320, 576)`. At 64 columns, one repeat suffices without scratch.

On native A2/A3 DSA-RP Tile IR, `GetRowReductionScratchGeometry` checks
the live rectangle, fewer than 255 active rows and pitches of at most
255 whole 32-byte blocks. `TRowReduceOps.hpp` uses no scratch up to
256 valid bytes per row. Above that, max and min fold into one 256-byte
segment per row. Sum copies one segment below two repeats. For wider
rows, `TRowSumOp::FillTmp` writes one segment per pair of complete repeats.
An odd repeat, a masked tail and `TmpProc` reuse these segments.
The four optimized FP32 shapes remain unknown (64 × 128, 32 × 256,
16 × 512 and 8 × 1024).

Require a matching target, instruction and descriptor contract before
sharing a physical scratch rule across paths. Neither declared direction
nor a printed operand position proves actual byte coverage. A recognizer
can use a scratch access as evidence for a new wait only if the guard
holds, the footprints prove overlap on that visit and the execution
model establishes that the wait would be new.

**Indexed and masked accesses.** For the native Tile forms, the collector
checks the target and arity. `tile.gather` and `tile.gatherb` read the
source and the index or byte-offset tile. `tile.gather_mask` reads the
source and keeps the mask on the call. All three write a fresh result.
`tile.gather_row` reads GM argument 1 and updates argument 0. Native
`tile.scatter` and A2/A3 `tile.scatter_mask` update argument 0 and read
the source and any index. For these tied updates, preserving untouched
elements leaves the old-value read unknown. `tile.mscatter` reads
arguments 0 and 1 and writes the tied GM destination 2.

For `tile.gather`, the scratch read describes incoming data. A2/A3
`TGather.hpp` writes scaled offsets to scratch for 16-bit sources and
uses the destination for 32-bit sources. Internal consumption of those
offsets adds no incoming read. A5 index gather ignores scratch. On A2/A3,
if the collector cannot verify the index type or show that the scratch
and index shapes and valid extents match, it leaves the scratch write
unknown. The selected Buffer recipe declares a scratch write on both
widths. These facts leave completion and byte coverage open.

Indexed Buffer recipes require positive function selection, a supported
signature and bound outputs. An enabled scope alone cannot prove that
`tile.scatter` exclusively consumes a zero base. With that selection,
physical operands are source, index and destination. The tied argument 0
has one write and no old-value read. For `tile.gather_compare`, the mask
view and full backing operand share logical workspace 2. Both physical
writes map to that slot. Ordered destinations 4 and 5 map to fields 0
and 1, even when a bound field is unused. Sparse projections retain
their field numbers without establishing the Buffer mapping.

**Scalar and MX operands.** A supported `tile.read` reads the tile and
retains its scalar indices. A supported `tile.write` writes argument 0
and ties its result to that argument. Its old-value read remains unknown.
The tie describes the emitter's rebinding even when the two names have
different allocation roots. For supported native Vec accesses on Ascend910
and Ascend950, PTOAS v0.85 auto-sync places both `tgetval` and `tsetval`
on the scalar pipe `S`. Unsupported signatures retain an unknown pipe.
On Ascend950, `tile.matmul_mx` and
`tile.matmul_mx_bias` read both matrices, both scales and any bias at
argument 4, then write a fresh result. `tile.tget_scale_addr` binds a
handle. The matrix instruction consumes the scale payload it names.
Ascend910 lacks these two lowerings. `tile.matmul_mx_acc` retains its
separate read-write accumulator contract without `init_cond`.

**Migration gate.** Inspect the same collector with
`testing._collect_dsa_operation_sites(function)` under the allocation
pass context. Compare slot facts in `test_dsa_operation_effects.py` and
whole-pair results in `test_dsa_reuse_penalty_recognizer.py`.
Use the same collector for any internal testing view. Keep the existing
whole-window checks for stores, assembly and bound extracts at the
footprint boundary. Review edge changes individually before replacing
the existing collector. No new solver inputs, synchronization insertion
or penalty policy are part of these steps.

The [operator inventory](#operator-inventory-at-the-allocation-boundary)
groups all Tile names by the evidence and additional checks they need.

### 2. Which physical bytes does one access touch?

**Which allocation does this operand use on this visit, and exactly which
bytes does it access in this direction?** Ask separately for the local
read and GM write of a store. Either answer can be useful on its own.

| Recognizer question | What the footprint supplies | What the caller still decides |
| --- | --- | --- |
| Can a refill reuse the old buffer without a new wait? | Root and exact runs for the old use and the new write | Whether the write is fresh, the old use is outstanding and placement would overlap |
| Can an intervening operation be ignored? | An empty access, or ranges that can be compared on a common root | Whether it executes and whether its entire effect is disjoint or already ordered |
| Does the first MAD initialize the accumulator? | Separate old-value read and write footprints with the predicate bound | Whether this is the first executing MAD and its write covers the relevant bytes |
| Which rows matter across a backedge? | The same query with each visit's indices | Which visits can follow one another and which windows to pair |

#### Physical access contract

Keep one pass-private `FootprintAnalysis` per function in
`src/ir/transforms/dsa/access_footprint.{h,cpp}`. Reuse the actual
`OperationSite` and `SlotEffects` from `operation_effects.h`. Two sites
can share a statement number. Two arguments can name the same value.
Identify the occurrence by its site and argument position or result field.
Project read and write on demand. No second access table is needed.
Use the same backend, pass context and function selection as
`CollectOperationSites` (`operation_effects.cpp`). Matching
directions alone cannot identify the Tile or Buffer lowering.

```cpp
struct StorageRef { std::optional<MemorySpace> space; VarPtr base; };
struct ByteRun { uint64_t offset, count, pitch, width; };
struct PhysicalAccess {
  StorageRef storage;
  std::optional<std::vector<ByteRun>> bytes;
};
```

| `bytes` | Meaning | Permitted use |
| --- | --- | --- |
| Present, nonempty | Exact root-relative union of runs | Prove coverage, overlap or disjointness in a common coordinate system |
| Present, empty | Proven no access in this direction | Ignore this direction alone, even if the root is unknown |
| `std::nullopt` | Unknown footprint | Retain any known root or space. Skip proofs that require these bytes. |

Default to unknown. A potentially active access without a proven root is
unknown. An unknown intervening access can block a proof within its alias
scope. It cannot supply a penalty witness, establish disjointness or erase
earlier accesses. Preserve `may_have_unlisted_effects` independently.

The caller supplies known scalar values in `VisitFacts`, keyed by IR
identity for one occurrence. The query follows scalar SSA definitions
and handles literals, checked index addition, multiplication and floor
modulo with a positive divisor. It limits one expression evaluation to
32 nodes and follows at most 16 uncached window definitions. Reaching
a limit leaves that result unknown. Static geometry is cached once per
function. The caller chooses visits and retains responsibility for path
feasibility and placement.

For `tile.matmul_acc`, `p=true` gives an empty incoming read. With
`p=false` the read is enabled but still needs a byte proof. With an
unbound `p` it is unknown. Evaluate the write independently. A lowering
rule may resolve an unknown direction when the necessary facts are present.

**Precision trade-off.** A store that reads 24 payload bytes and might
read 8 padding bytes returns unknown. Neither 24 nor 32 is exact.
Production uses exact rows for directional stores
(`reuse_access_analysis.cpp:790–796`) but accepts guaranteed subsets for
Mat transfers (`reuse_mat_transfers.cpp:133–151`). Defer those partial
proofs. Record missed production cases before considering a separate
guaranteed set. Require a concrete disjointness use case before adding
a conservative upper bound.

**Workspace lifetime.** Read denotes consumption of incoming contents.
In the 80-column row sum above, the write covers the two scratch runs.
An internal reread consumes the values just written. It adds no dependency
on previous scratch contents. At 64 valid columns both scratch directions
are empty. Keep unresolved workspace slots until the lowering is checked.

A refill that already waits for the scratch write might still need to
wait for the reread. Conversely, if only the first of two written segments
is reread, its late release says nothing about a refill of the second.
Execution analysis may combine phases only when their conflict and ordering
rules are equivalent for the overlapping bytes, including issue and release.
Otherwise analyze the phases separately or leave the comparison unresolved.
A bound on the last use can prove an existing wait covers all uses. It
cannot by itself prove a new wait. Leave any unaccounted internal touches
unresolved without expanding the proven writes.

#### Resolve storage, then apply the instruction contract

1. **Find the allocation.** Use `GetTypeMemRef` and `MemRef::base_` in
   its memory space. Obtain local extents from `allocation_plan.cpp:42–68`,
   including shared members and declared capacity. Keep known roots
   outside the placement problem. A null base restricts uncertainty to
   the known space, or all spaces if unknown. Emit no root-relative runs
   without a root. Distinct GM parameter names alone cannot prove disjointness.
   In `y = tile.write(x, ...)` followed by `tile.add(y, y)`, the emitter
   rebinds y to x even if their base tokens differ
   (`test_dsa_operation_effects.py:84–101`). The tied result has no
   separate write. Until the conflict is resolved, keep the root
   uncertain through both later operands and any derived views. Propagate
   uncertainty through copies, branch yields and loop-carried values.
2. **Prove the origin.** Use a verified flat offset or compose the root
   origin and native view indices with inherited pitch. Check each link,
   including the selected arm of a join. Compose `BufferViewAnalysis` from
   `include/pypto/ir/transforms/utils/buffer_view_analysis.h:51–59` with
   definition checks. Its fallback can return the input as its own root
   with zero offsets. That alone proves no provenance. A resolved
   `byte_offset_` already includes the slot contribution (`memref.h:66–67`).
   For two 256-byte slots, slot 1 and a further 32-byte displacement give
   288. Verify that the offset agrees with the selected slot. Reject
   `[240, 272)` for slot 0 even though it fits the 512-byte allocation.
3. **Resolve the live descriptor.** Two handles can share bytes and have
   different valid extents. If a `tile.set_validshape` through an alias
   could change this handle and its current extent cannot be proved,
   return unknown for directions that depend on it.
   Reuse `tile_view_semantics.h` and `storage_size.h` for layout and packing.
   A valid shape or allocation extent alone proves no padding access.
4. **Map the selected instruction.** Keep target and lowering checks beside
   the byte formula. Reuse geometry across instructions with identical
   contracts. For a dense 8 × 32 FP32 Vec root at offset zero, scalar
   index (3, 16) selects `[448, 452)`. The emitter flattens by tile shape
   (`src/backend/ascend/pto_ops_memory.cpp:985,1016`). Applying a pitched
   store formula to a scalar subview requires separate proof. The same
   emitter elides a statically empty ordinary store but preserves phased
   stores (`:568–578`). Keep unsupported paths unresolved.

A run describes `count` half-open intervals of `width` bytes starting at
`offset + i * pitch` for `0 ≤ i < count`. Require positive count and width.
Use an empty list for the empty set. Check arithmetic before computing
offsets and the last exclusive end. Merge adjacent rows without filling
gaps. Bound the number of runs. On overflow, invalid geometry or exhausted
capacity, return unknown coverage for the affected direction. Never
return a partial list as exact or treat failed arithmetic as disjointness.

**Nested Vec slice.** In production's
`test_dsa_rp_nested_store_footprint_uses_native_pitch_once`, an 8 × 32
FP32 root has 128-byte rows. Slices at (1, 8) and (2, 8) place the final
2 × 8 view at (3, 16). Its origin is `3 * 128 + 16 * 4 = 448`. The leaf
annotation says 384 because it used the intermediate width. The store
reads `[448, 480)` and `[576, 608)`. Using the bounding interval would
invent a read in the gap.

**Mat extract.** Treat the windows in `test_terminal_mat_slice_pairs`
as a geometry check. Require independent proof that both footprints
are exact before using them. For the tested INT8 layout, the final
32 rows of a 96 × 64 panel occupy two stripes. Binding
`k = 2` for a source row of `32*k` gives `(2048, 2, 3072, 1024)`.
The result can fill a whole Right tile while the Mat read stays partial.
For a refill writing `[0, 3072)` relative to B, the two candidate pairs are
`([2048, 3072), [0, 3072))` and `([5120, 6144), [0, 3072))`. With A at
0 and B at 3072 only the second pair overlaps.

#### Implemented coverage and limits

The private query checks native A2/A3 lowering when the function uses Tile IR.
It preserves separate read and write answers even when one side is unknown.
The following table covers active directions. A disabled direction is empty.

| Operation | Exact or empty when proved | Where evidence is missing |
| --- | --- | --- |
| Vec load and store | Direct full aligned load writes and ordinary store reads through certified descriptors, including pitched slices. A statically elided store reads nothing. | GM bytes, phased stores, uncertain padding or a mutable live descriptor |
| Dense Vec instructions | Full literal fill writes, pointwise arithmetic and direct floating casts read and write the certified local tiles below. | Partial blocks, unsupported forms, scratch-backed casts and uncertain live extents |
| Column broadcast and gather | TCOLEXPAND reads the row only. Row-axis mask gathers write the compact result, including checked aligned one-row slices. Indexed TGATHER reads INT32 indices and writes scratch only for 16-bit data. All three write full results. | Mask and indexed source bytes, partial geometry, aliasing or mutable descriptors |
| TFILLPAD | A certified full padded destination supports an aligned store. For 4 × 8 FP32 with three valid source rows the store reads 128 bytes. | All producer accesses. PTOAS selects in-place mode when placement coalesces the two roots, skipping the row copy. |
| Scalar Vec access | A selected lane of a direct dense load or literal full, including a checked slot displacement | Other producers, an out-of-range index or an unresolved slot |
| Row sum, max and min | For FP16 and FP32, aligned source reads, compact DN column writes and pitched scratch writes can be exact. Incoming scratch reads are empty on the proved paths. | Unresolved masks, shared handles, optimized shapes and unsupported pitches or repeat counts |
| Mat load | A full, aligned ND or canonical blocked NZ partition writes all NZ groups for INT8, FP16 or BF16. The GM read stays unknown. | Partial groups, invalid strides, uncertain partition dimensions or offsets outside the supported forms |
| Mat extract and move | An aligned transfer reads the selected NZ groups and writes the full Left or Right tile. The INT8 Right path requires whole 32 × 32 transpose blocks. | A missing index, an unverified layout or rounding at a boundary |
| MAD and FIX | MAD reads complete Left and Right operands and writes complete 16 × 16 Acc boxes across the full row pitch. Accumulation reads that range, initialization skips the old Acc read and an unbound predicate leaves the Acc read unknown. An ordinary FIX store reads its own full Acc rectangle. | Partial boxes, promoted single rows, unsupported dtype combinations or K greater than 4095 |

With local DSA-RP storage, `TLoadGm2L1Nd2nz` uses the full partition and
Mat row pitch independently of a bare runtime GM index. For NZ, the
analysis accepts dense rank-five strides and a single-batch partition
`[1, C/C0, R/16, 16, C0]`, where C0 counts elements in a 32-byte line.
The native `CheckNzFormat` checks the product of batch count, column blocks
and C0. `TLoadGm2L1Nz2nz` iterates over batches. The analysis checks offsets,
both shape tuples, fewer than 4096 bursts and at most 65535 rows. A wide
GM gap uses individual bursts. The 96 × 64 INT8 load writes 6144 bytes in either layout.

Both MAD forms read the same full inputs regardless of initialization.
In `test_partial_box_column_write_preserves_live_suffix`, a static Right
update narrows the MAD write to 1024 bytes while FIX reads 2048. The
partial operand reads and the seed MAD write remain unknown.

#### Dense Vec instructions and store descriptors

The descriptor establishes store geometry. Producer accesses require their
own instruction proof, and release requires separate evidence.

For full FP32 Vec `a[4,16]`, FP16 Vec `b[4,16]` and FP32 Vec `d[2,32]`
from ordinary loads, vary the definition of `c` in this example.

```python
c = pl.tile.add(a, a)
return pl.store(c, [0, 0], out)
```

| Definition or use | Local store read |
| --- | --- |
| Load or literal full, 4 × 16 FP32 | `[0,256)` |
| `add(a,a)` or direct cast of b to FP32 | `[0,256)` on the result. Add reads each input slot over 256 bytes. Cast reads 128 bytes. |
| `c = a` or `reshape(d,[4,16])` | `[0,256)` on the shared base. The definition only establishes a descriptor. |
| Slice 2 × 8 at (1,8) after copy or reshape to 4 × 16 | `(96,2,64,32)` covering `[96,128)` and `[160,192)` |
| Copy or reshape of that pitched slice | Unknown |

These proofs require native A2/A3 Tile IR with effective DSA-RP planning.
`DefinitionIndex` records direct assignments in lexical order, including copies.
Calls must match both expression and binding. Conflicts propagate through ties,
joins and loop backedges.

`DeclaredWindow` requires a local unpinned `tile.alloc`, one unindexed slot,
zero offset and a fully valid static rank-two plain Vec. Dense physical size,
reference size and allocation extent must agree within Vec capacity.
InitMemRef clears the MemRef pin flag and emits allocations for parameters,
so the check uses the allocation statement and excludes Vec parameter bases.

The native paths in `pto_ops_elementwise.cpp` include FP16 and FP32 add, sub,
mul, minimum, maximum and abs, plus FP32 adds, subs and muls. Literal
`tile.full` uses TEXPANDS for FP16, BF16, FP32, INT16 and INT32.
The direct TCVT path in `pto_ops_cast.cpp` supports FP32 conversions to
and from FP16 or BF16. It excludes explicit scratch and requires
`PlanOpScratch` to return `NotRequired`.

The proof checks backend support, equal shapes, dense operands, known effects
and one directly bound, untied payload result. Rows must contain whole
32-byte blocks and fit the 255-block repeat stride for producer access.
An aligned store can still be exact when a cast reads a partial source block.
`TBinOp.hpp`, `TBinSOp.hpp`, `TUnaryOp.hpp` and `TCvt.hpp` use the destination's
live rectangle. Changing it invalidates reads and writes. Inputs need live
local descriptors. TADDS and TSUBS writes also require matching live shapes.
A 4 × 16 FP32 load, add, FP16 cast and store use 256, 256 and 128 bytes.

For full aligned ND transfers, `TLoadGm2ubNd2nd` and `TStoreUb2gmNd2nd` derive
local bursts independently of an unbound scalar parameter or loop index.
Known offsets must fit. Unresolved expressions and GM byte ranges stay unknown.

A copy or reshape needs a certified dense non-slice parent with identical
base, offset, dtype and byte count. A copy retains the native view root and
pitch. A supported reshape checks the requested shape and starts a new view
root with its own pitch, 64 bytes instead of 128 in the example. A slice
inherits the parent's descriptor key and uses the native pitch, including
the nested slice case above.

For local `c = a`, addressed PTO declares two `pto.alloc_tile` handles at
one address. Narrowing either to 2 × 16 leaves stores through the other exact.
The changed handle and its slices have unknown live extents. A parameter
copy instead uses one caller handle. Both reads stay unknown, as does a
store of a loop-carried add on that parameter base.

The analysis indexes mutations after definitions, including later loop updates.
For eligible local single-slot handles, it follows `set_validshape` ties only
for invalidation. An unresolved mutation still invalidates all Vec descriptors.
Only static geometry is cached. Each visit can resolve up to 16 dynamic
links and evaluate up to 32 nodes per scalar expression.

Separate pre-placement roots can share an address. TFILLPAD retains unknown operation effects.

#### Consolidation with production

Use `feat/dsa-rp-production` at `a4bbcf94` as a source of checked arithmetic,
instruction contracts and regression cases. Keep this branch's operation
collector and current IR utilities. Production's `reuse_footprint.cpp`
also handles endpoint selection and completion proofs. Those belong to
execution analysis here.

| Production source | Decision |
| --- | --- |
| `include/pypto/ir/transforms/utils/physical_access.h:24–77` and `tests/ut/cpp/physical_access_test.cpp` | Reuse the subtraction-first bounds check and adjacency math. Keep a single optional list of exact runs for stripes and tails. Test empty sets separately from unknown coverage. |
| `src/ir/transforms/dsa/reuse_footprint.cpp:205–216,379–577,1403–1430` | Adapt checked offsets, view-chain checks, store partitions and scalar lanes. Recheck the target, alignment, live validity and emitter path. |
| `reuse_footprint.cpp:694–846` | Recover NZ group pitch, complete groups and a separate tail. Verify each Mat load, move or extract contract and transpose mode before using the formula. |
| `reuse_access_analysis.cpp:1808` and `reuse_footprint.h:159–234` | Retain the validity questions. Leave interval IDs, traversal, special pair proofs and pricing diagnostics outside the query. |

#### Implementation plan for the physical access query

Start from `d0d37c9e` with production at `a4bbcf94` as a reference.
The existing `reuse_penalty_recognizer.cpp:144–170,212–228` tests whole windows
using allocation size, validity and special call checks. The new query
must distinguish a four-byte scalar lane, a full read and two separated
rows on the same allocation. Validate those facts alongside the current
recognizer in tests. Keep the existing edge path active and avoid a second
analysis in normal compilation. Switching the recognizer over requires
a later review of edge differences and is outside this milestone.

**1. Establish the contract with a scalar access.** In
`src/ir/transforms/dsa/access_footprint.h` and `access_footprint.cpp`
add the types above and a single query. Register the source beside
`operation_effects.cpp` in `CMakeLists.txt:201–205`. The following sketch
shows how the caller supplies the original site, slot and direction.

```cpp
enum class Direction { Read, Write };

class FootprintAnalysis {
 public:
  // Constructor and private fields omitted.
  PhysicalAccess Describe(const OperationSite& site, const SlotEffects& slot,
                          Direction direction, const VisitFacts& visit) const;
};
```

- Index the plan's extents by base once. The analysis owns this lookup
  and reads it during queries. Keep interval numbers outside. Reuse the collected sites
  for ties and positions. Keep `VisitFacts` empty until step 3. Map
  `Never` to an engaged empty vector. Use `std::nullopt` for an unresolved
  guard, unmodelled `Submit` or unsupported active effect.
  A tied result contributes no duplicate update. Propagate conflicting
  roots to dependent uses. Preserve any independently known space.
- Check every run using production's `FitsWithin` arithmetic. After
  checking positive count and width, require `offset <= extent` and
  `width <= extent - offset`. For multiple rows require
  `pitch <= (extent - offset - width) / (count - 1)`. Check index
  conversion, products and sums before constructing runs. Start with
  room for two runs, enough for full NZ groups and one tail. A run can
  contain many rows. Reject the entire answer on failure.
- Use `SupportsTileScalarAccess` in
  `src/backend/ascend/ascend_tile_access.cpp:50` and the selected
  lowering. Start with native A2/A3 unpacked, dense, byte-addressable
  Vec root tiles and in-bounds constant indices. Require an identified
  owner such as a supported direct load in the collected sites. Offset
  zero alone is insufficient. Leave unverified forwarding, views and
  joins unknown. Prove the lane for
  `tile.read` or the write of `tile.write`. Preserve the latter's
  unresolved incoming read. Keep scalar subviews and packed types unknown.
- **Gate.** Add `tests/ut/cpp/dsa_access_footprint_test.cpp` and register
  `pypto_dsa_access_footprint_test` in `tests/ut/cpp/CMakeLists.txt:28–35`
  with `pypto_native_objects`, the private source include directory and
  assertions enabled. Check zero lengths, a final byte at the boundary,
  unsigned overflow, adjacency, gaps and exceeding the run limit. Exercise
  the real query on a scalar. Expect `[448, 452)` for the example above,
  empty for the tied result, and unknown for an unbound index.

**2. Resolve native views and aligned Vec stores.** Extend the same
analysis with a definition index and `BufferViewAnalysis`. Cache
provenance and cumulative static offsets once per value. Check the
owner, every parent window, inherited pitch and storage identity.
Treat an unsupported join, unproved offset or missing extent as unknown.
Accept a differing leaf annotation only for a verified native slice
chain with an explained intermediate-width calculation.

- Index potential descriptor mutations once. Initially invalidate
  dependent geometry for the whole function on a possibly affected
  handle, even if an update occurs textually later. Include alias chains
  and loop backedges. Widen uncertainty to the root or space when
  necessary. Sharing bytes alone never transfers a valid extent.
- Adapt production's store checks at `reuse_footprint.cpp:379–577`.
  Start with ordinary native A2/A3 Vec-to-ND stores. Verify the partition,
  supported dtype, descriptor limits, aligned origin, pitch, complete
  32-byte blocks and row bounds. A proven elision yields empty. Keep
  phased stores, uncertain padding and unsupported Buffer paths unknown.
  Leave the GM side independent. Add the supported dense Vec refill
  write as the other endpoint, checking its own load contract
  (production `reuse_footprint.cpp:978–984` and
  `src/backend/ascend/ascend_tile_access.cpp:216–227,261–263`).
- A direct `tile.load` or literal `tile.full` can establish the owner
  of a dense Vec window. Its provenance alone cannot prove which bytes
  the producer writes. A runtime GM origin can leave the DMA footprint
  unknown while a later scalar lane has an exact local offset.
- **Gate.** Test the nested slice, the unaccessed gap, the ordinary
  zero-extent case, the phased control and a six-element FP32 tail.
  Test a later alias update reaching the next visit, and two independent
  handles sharing storage. Require independent proof for each descriptor.

**3. Bind a visit without enumerating it.** Add a read-only lookup of
known scalar values by IR identity to `VisitFacts`. Resolve literals
and direct bindings first. Evaluate only checked integer operations
needed by the cases, such as a scaled row and a modulo slot. Unsupported
expressions, overflow, ambiguous paths and missing values stay unknown.
Bind `If(expr, sense)` separately per direction. Use the existing
`MemRef` slot metadata and validated offset once. Derive a changing
valid extent only from a proved current descriptor and supplied values.

- **Gate.** Query the same site under two bindings and then with no
  binding. The alternating-row fixture must yield `[0, 32)`, `[64, 96)`,
  then unknown. Check the 288-byte origin, a slot crossing and a
  conflicting offset. Bind the existing MAD predicate to true, false
  and unknown. Check the disabled read is empty before adding Acc
  geometry. An enabled read still needs its own byte proof.

**4. Check internal workspace use.** Require a direct load or literal fill,
a separate `tile.create` workspace and an unpadded single-column result.
Check the three local allocations and descriptor mutations independently.
The source read uses the live row width and physical source pitch. The
destination stride is one element, so a compact DN column writes adjacent
elements. Require full blocks for source reads and result writes.

- **Gate.** Compare 4 × 512 and 8 × 512 FP32. Both have exact scratch
  runs. The 16-byte result stays unknown and the 32-byte result is exact.

**5. Validate boxed layouts separately.** Check ND and NZ loads, move
and extract paths, including transpose and alignment. Evaluate FIX and
MAD using the boxed Acc geometry in `reuse_footprint.cpp:246–259,598–673`.
Keep initialization predicates separate from byte geometry.

- **Gate.** Compare compact runs against independently enumerated bytes
  in small C++ cases. Verify stripe gaps, full groups, a partial tail,
  and a write covering complete boxes in part of an Acc allocation.
  Check dtype and K limits. Require unknown for partial boxes, including
  the `m == 1` promotion. For each production example classify each
  direction as exact, empty or unknown. If the lowering proves only
  a subset, require unknown even when the arithmetic reproduces the
  production windows. Record the affected case and missing proof here.
  Never relax exactness to match an edge count.

#### Validation across packages

Call `testing._collect_dsa_physical_accesses(function)` on the IR at
entry to `AllocateMemoryAddr`. The private adapter in
`python/bindings/modules/testing.cpp` uses `BufferIRFunctionScope`,
collects sites and builds the plan once. Each record includes `site`
(the zero-based ordinal shared with the operation probe), `is_result`, `index`, `direction`, `space`,
`base` and `runs`. The stub in `python/pypto/pypto_core/testing.pyi`
defines the result type. Unknown runs are `None` and empty runs are `[]`.
The operation probe still works before allocation planning. The Python
adapter only projects results. Test visit bindings directly in C++.

Use the default pipeline capture in
`tests/ut/ir/transforms/test_dsa_operation_effects.py:21–48` and extend
the scalar and fragmented store cases in that file. For example, on
the existing 4 × 16 FP32 Vec source, the second store reads local row 1
even though the GM offset selects row 2. Compare the projected read
with `[(64, 1, 0, 64)]` after canonicalizing a single row to pitch zero.
Check that a fence leaves footprints unchanged. Keep current operation
facts and `test_dsa_reuse_penalty_recognizer.py` edge expectations intact.

Index definitions, extents and descriptor uncertainty in a fixed number
of traversals. Given the existing allocation plan, keep query construction
and one static sweep within O(N log N) time and O(N) space. Memoize
shared view chains, bound expression work per query and avoid expanding
rows outside small test oracles. No pass
option, solver change, new public IR or production tracing is required.

Run these checks in the implementing worktree after each package.

```bash
source .claude/skills/testing/load-env.sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel "$PYPTO_BUILD_JOBS"
ctest --test-dir build -R pypto_dsa_ --parallel "$PYPTO_TEST_JOBS" --output-on-failure
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python -m pytest tests/ut/ir/transforms/test_dsa_*.py -n "$PYPTO_TEST_JOBS"
```

At the final gate run all native tests and
`tests/ut/ir/transforms/test_allocate_memory_addr_pass.py`, then check
both translations. Review unsupported directions before proposing any
change to whole-pair recognition. Before merging the larger redesign,
connect the validated query to a production consumer or remove unused
paths. Keep test projections free of independent recognition logic.

## From access facts to placement

The [reuse recognition principles](dsa-rp-recognition-principles.md)
describe how to test whether a hazard would introduce a new wait.
Translate the two exact sets by their candidate bases. Intersection
proves shared bytes on a feasible visit. Disjoint sets rule out a byte
conflict for that pair. An unknown footprint leaves byte overlap
unresolved. A partial overlap cannot establish
a full overwrite. Preserve paired windows from the same execution together.
Crossing ranges from unrelated iterations can invent a hazard. If expanding
a witness exceeds the bound, skip it in full. An empty footprint yields
no witness. An empty solver window list means whole-allocation pricing.

The [solver](dsa-rp-design.md) already tests paired windows at candidate
bases and charges a record once. The current `RecognizedReusePenalty` and
`memref_dsa_adapter.cpp` carry only whole pairs. A later change must preserve
the windows through that boundary. No per-placement rerun of synchronization
analysis is needed. Stream preferences and timing calibration are separate
from the evidence for a new dependency.

## Operator inventory at the allocation boundary

At `5d2ba7a5`, the PyPTO registry exposes **152 public Tile operators**.
Of these, **78** are candidates for two generic rules in
`DescribeOperation`. These counts measure how many names fit the proposed
rules. They do not measure executed calls, complete footprint coverage or
performance. A name can have several signatures and may disappear before
allocation.

| Proposed handling | `NoAccess` | `Functional` | `Unknown` | Total |
| --- | ---: | ---: | ---: | ---: |
| Retain the site without a payload access | 12 | 0 | 0 | 12 |
| Read tile inputs and write tile results | 0 | 66 | 0 | 66 |
| Check the actual operand roles or lowering | 0 | 11 | 46 | 57 |
| Inspect the replacements from earlier passes | 0 | 5 | 4 | 9 |
| Require a protocol or target contract | 0 | 0 | 8 | 8 |
| **Total** | **12** | **82** | **58** | **152** |

The columns come from `GetExecutionMemoryAccessEvidence()`. The rows
are a design recommendation. Each name appears once under the first
question that needs attention. Keep roles, effects and ties independent
when describing a call. These groups are a review checklist, with no
need for a new enum or a name-based dispatch table. The lists below omit
the `tile.` prefix.

### Generic rules

For `NoAccess`, preserve declarations, view provenance and scalar
dependencies. A declaration does not initialize its storage.

| Purpose | Count | Names |
| --- | ---: | --- |
| Storage declarations and bindings | 4 | `alloc`, `create`, `bind_reserved_mat`, `bind_scale_addr` |
| Views and descriptor updates | 5 | `reinterpret_view`, `reshape`, `set_validshape`, `slice`, `transpose_view` |
| Scalar execution IDs | 3 | `get_block_idx`, `get_block_num`, `get_subblock_idx` |

For these `Functional` operations, visit the actual tile inputs and
tile-typed results. Preserve scalar dependencies and skip absent optional
operands. Both inputs to broadcast arithmetic carry data. For example,
`col_expand_add` consumes both inputs, while plain `col_expand` uses its
first input only for shape. The same effect rule can cover a matrix product
and a vector add even though pipe inference and byte layouts differ.

| Purpose | Count | Names |
| --- | ---: | --- |
| Unary and scalar arithmetic | 15 | `abs`, `adds`, `divs`, `exp`, `fmods`, `log`, `lrelu`, `maximums`, `minimums`, `muls`, `neg`, `recip`, `relu`, `sqrt`, `subs` |
| Binary and carry arithmetic | 11 | `add`, `addc`, `addsc`, `div`, `fmod`, `maximum`, `minimum`, `mul`, `sub`, `subc`, `subsc` |
| Logic, shifts and comparisons | 11 | `and`, `ands`, `cmp`, `cmps`, `not`, `or`, `ors`, `shl`, `shls`, `shr`, `shrs` |
| Broadcast arithmetic | 13 | `col_expand_add`, `col_expand_div`, `col_expand_expdif`, `col_expand_max`, `col_expand_min`, `col_expand_mul`, `col_expand_sub`, `row_expand_div`, `row_expand_expdif`, `row_expand_max`, `row_expand_min`, `row_expand_mul`, `row_expand_sub` |
| Reductions and data transforms | 8 | `col_max`, `col_min`, `col_prod`, `concat`, `dequant`, `fillpad_expand`, `mrgsort_format1`, `quant` |
| Generated results | 2 | `full`, `random` |
| Matrix products, bias and scales | 6 | `gemv`, `gemv_bias`, `gemv_mx`, `gemv_mx_bias`, `matmul`, `matmul_bias` |

### Calls that need a closer look

First apply the available registry facts, then resolve only the remaining
questions. A single operator can need several of the following checks.

| Purpose | Count | `Functional` | `Unknown` |
| --- | ---: | --- | --- |
| Transfers and optional controls | 7 | `load`, `move` | `store`, `extract`, `extract_into`, `gather_row`, `assemble` |
| Scalar element accesses | 2 | — | `read`, `write` |
| Descriptor and payload roles | 2 | — | `col_expand`, `row_expand` |
| Accumulator ties and initialization | 4 | `gemv_acc`, `gemv_mx_acc`, `matmul_acc` | `matmul_mx_acc` |
| Scaled matrix inputs | 2 | — | `matmul_mx`, `matmul_mx_bias` |
| Scratch in reductions | 9 | — | `col_argmax`, `col_argmin`, `col_sum`, `row_argmax`, `row_argmin`, `row_max`, `row_min`, `row_prod`, `row_sum` |
| Scratch in math and selection | 11 | `cast`, `ci`, `sels` | `prelu`, `rem`, `rems`, `row_expand_add`, `rsqrt`, `sel`, `xor`, `xors` |
| Scratch, tuple fields and layout conversion | 5 | `sort32`, `tmov_x2zz`, `tquant_mx_raw` | `mrgsort_format2`, `transpose` |
| Indexed and masked accesses | 8 | — | `gather`, `gather_compare`, `gather_mask`, `gatherb`, `mgather`, `mscatter`, `scatter`, `scatter_mask` |
| Padding, validity and partial inputs | 7 | — | `fillpad`, `fillpad_inplace`, `part_add`, `part_max`, `part_min`, `part_mul`, `tri` |

- **Operand identity and direction.** Retain GM endpoints, scalar indices
  and optional scale tiles. Distinguish a descriptor from a payload and
  an actual destination from a tied result. For `assemble` and `write`,
  the functional update preserves untouched data. Require separate
  evidence before inferring a physical read of those bytes.
- **Initialization and result ties.** Resolve the accumulator read using
  the condition only for signatures that have one. The MX accumulator
  forms lack `init_cond`. For `gather_compare` and `tquant_mx_raw`, track
  the two result fields separately from the written workspace arguments.
- **Optional and variable operands.** In `mrgsort_format2` the final
  operand is scratch and the preceding two to four operands are sources.
  In `mgather`, slot 2 can be absent, a valid shape or GM scratch.
  Resolve the signature before asking which operands access data.
- **Lowering-specific use.** A scratch declaration alone cannot establish
  a read. For example, `col_sum` has a single-input form and a form with
  a temporary. `transpose` may use a temporary or a different path.
  Keep indexed, masked or partially valid access bounds in the footprint
  query. A known source read can have an unknown extent.

These rows describe registry routing. The collector resolves the supported
forms above locally. In Mat element mode, `mgather` writes GM scratch
at argument 2 without reading its incoming contents. The exact byte
coverage remains unresolved.
The remaining math and selection forms `prelu`, `rem`, `rems`, `rsqrt`,
`sel`, `xor` and `xors` still lack a complete local contract. The same
holds for `fillpad`, `fillpad_inplace`, `part_add`, `part_max`, `part_min`,
`part_mul` and `tri`. Preserve any declared workspace facts and keep
unproven payload directions open.

### Earlier lowering and protocol boundaries

For these nine names, check what reaches `AllocateMemoryAddr`.
`LowerCompositeOps`, `FlattenTileNdTo2D`, scatter conversion and
`ExpandMixedKernel` can replace the original sites. Use the actual
replacement operations. For example, the Tile path lowers a two-tile
`select` to `create` and `sel`. At allocation the declaration has no
payload access and the replacement `sel` still has unknown directions.
A surviving form needs its own evidence.

| Purpose | Count | `Functional` | `Unknown` |
| --- | ---: | --- | --- |
| Composite operations | 4 | `cos`, `select`, `sin` | `tquant_mx` |
| Batch flattening and scatter conversion | 3 | `batch_matmul`, `batch_matmul_acc` | `scatter_update` |
| Mixed-kernel boundaries | 2 | — | `aic_gather`, `aiv_shard` |

The following eight entries all have `Unknown` execution evidence.
Preserve known effects while leaving unsupported issue or release facts
unresolved.

| Purpose | Count | Names |
| --- | ---: | --- |
| Cross-core transfer and ownership | 6 | `mark_remote_written`, `tpop_from_aic`, `tpop_from_aiv`, `tpush_to_aic`, `tpush_to_aiv`, `tpush_to_aiv_direct` |
| Address state or unresolved lowering | 2 | `tget_scale_addr`, `expands` |

A peer may own the write. For example, the A5 emitter treats
`mark_remote_written` as a record of a write that already happened.
`tget_scale_addr` binds a derived address. Neither declaration suffices
to infer an ordinary local payload write. For `expands`, require a
supported lowering before inferring a scalar fill.

An unsplit `tile.tpush_to_aiv` with a supported rank-two Acc tile reads
payload argument 0 and never writes it. This analysis covers the native
form with explicit `split=0`. With confirmed Buffer selection, `buffer.peer_push` reads
the same argument and defaults an omitted split to zero. Enabling Buffer
IR alone supplies no such evidence. This transfer retains possible unlisted
effects and unknown ordering, pipe, byte coverage and source release.
A GM Tensor entry push releases a descriptor. Reverse, direct, split and
lane-stride transfers require their own evidence.

### Related sites outside the Tile count

The distributed namespace adds four public transfers, `pld.tile.get`,
`pld.tile.put`, `pld.tile.remote_load` and `pld.tile.remote_store`, plus
the internal `pld.tile.get_async` and `pld.tile.put_async`. All six have
`Unknown` execution evidence. Record local operands, result ties, session
and scratch effects where available. Remote destination visibility alone
cannot establish local source release.

The 38 public system operations deserve a separate check because a site
can affect ordering without a Tile result. Preserve the actual scope,
event identity and any memory operands. For example, `syncall` can take
GM workspace and `set_quant_vector` consumes a control tile. Do not treat
every system call as a completion barrier. Device controls such as
`set_ffts`, `set_quant_scalar` and `set_quant_vector` still lack a
complete local description. Event matching and byte ranges remain
separate queries.

| Purpose | Count | Names without `system.` |
| --- | ---: | --- |
| Pipe barriers | 8 | `bar_all`, `bar_fix`, `bar_m`, `bar_mte1`, `bar_mte2`, `bar_mte3`, `bar_s`, `bar_v` |
| Signals and waits | 9 | `set_flag`, `wait_flag`, `sync_src`, `sync_dst`, `set_intra_block`, `wait_intra_block`, `sync_set`, `sync_wait`, `syncall` |
| GM ordering and cache control | 2 | `fence`, `cacheinvalid` |
| Pipe initialization and buffer ownership | 10 | `aic_initialize_pipe`, `aiv_initialize_pipe`, `get_buf`, `rls_buf`, `import_peer_buffer`, `reserve_buffer`, `talloc_to_aic`, `talloc_to_aiv`, `tfree_to_aic`, `tfree_to_aiv` |
| Device state and control operands | 3 | `set_ffts`, `set_quant_scalar`, `set_quant_vector` |
| Scalar queries and task control | 6 | `available_aiv_count`, `available_cluster_count`, `task_dummy`, `task_invalid`, `task_is_valid`, `set_outer_calendar_hash` |

### How to check this inventory

Filter `ir.get_public_op_names()` by namespace and query
`testing.get_execution_memory_access_evidence(name)` for each Tile name.
Cross-check `src/ir/op/tile_ops/` and the internal transfer registrations
in `src/ir/op/distributed/async_session.cpp`. Inspect the actual lowering
in `src/backend/ascend/` for conditional roles. Repeat the check when a
registration changes. The counts include every public name in the listed
namespaces regardless of target support. Other IR families, including
Tensor, Buffer, Reg and SIMT, are outside this inventory.

## Reference tests and design sources

Use the production tests under `tests/ut/ir/transforms/` at `a4bbcf94` as
acceptance cases. Check operand roles and ties in `test_dsa_execution.py`,
view pitch in `test_dsa_reuse_penalty_recognizer.py`, split reads in
`test_dsa_mat_refill.py` and visit-specific pairs in `test_dsa_dynamic_store.py`.
Compare the access facts first, then the hazard with and without a fence
or an independent index. Matching an address alone cannot validate a rule.

This design borrows per-operand [MLIR memory effects](https://mlir.llvm.org/docs/Rationale/SideEffectsAndSpeculation/),
[bufferization's result ties](https://mlir.llvm.org/docs/Bufferization/) and
[LLVM's location-based alias queries](https://llvm.org/docs/AliasAnalysis.html).
Relative byte runs and issue information come from PyPTO's lowering contracts.
