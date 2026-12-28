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
it knows about. The footprint query below is still a design proposal.
This sketch shows how the two queries fit together.

```cpp
auto effects = DescribeOperation(site, backend, lowering);
index.RecordSite(site, effects);

// Later, for an execution under consideration
auto bytes = DescribeFootprint(index.GetAccess(id), storage, bindings);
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

The implementation in `src/ir/transforms/dsa/operation_effects.cpp`
visits calls and submissions in the flattened statement form seen by
the allocator. The site keeps the original operation and optional SSA
result. A tied field also retains its binding and argument index for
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
The proposed footprint query could refine an unknown scratch access at
a particular visit. For plain native A2/A3 row sum, take a source and a
scratch tile each with shape 2 × 80, FP32 elements, a row pitch of 80
elements and both rows valid. With 80 valid source columns, the reduction uses scratch
and touches the first 64 elements of each scratch row. The byte runs
relative to scratch are `[0, 256)` and `[320, 576)`. With 64 valid
columns, one repeat suffices and scratch is unused. Both cases retain
the source read. This example requires the stated layout and live width.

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

Resolve one occurrence under supplied loop indices and conditions. An
unbound value stays unknown. The caller chooses the visit. The footprint
query never picks a last iteration or compares two operations.

```cpp
struct ByteRun { uint64_t offset, count, pitch, width; };
struct Footprint {
  StorageRef storage;
  Runs guaranteed;
  std::optional<Runs> possible;
};
```

`storage` identifies the memory space and allocation root, or the affected
scope if unresolved. For an executing access, **guaranteed ⊆ touched ⊆ possible**.
Two empty sets mean no bytes. An absent upper bound means unknown coverage.
A `ByteRun` denotes `count` half-open intervals of `width` bytes at root-relative
offsets `offset + i * pitch`. One row represents a contiguous interval.
Use a bounded list for split layouts. Defer general symbolic set operations.

Use `MemRef::base_` for identity. Establish the origin from a proven flat
offset **or** the root origin and composed view indices with inherited
pitch. Count a resolved slot offset once. Reuse `BufferViewAnalysis` in
`include/pypto/ir/transforms/utils/buffer_view_analysis.h` for Vec views,
plus `tile_view_semantics.h` and `storage_size.h` for layout and packing.
Check arithmetic and root bounds. Neither the allocation size nor the
logical valid shape proves that a hardware operation touches padding.

**Nested Vec slice.** In production's
`test_dsa_rp_nested_store_footprint_uses_native_pitch_once`, an 8 × 32
FP32 root has 128-byte rows. Slices at (1, 8) and (2, 8) place the final
2 × 8 view at (3, 16). Its origin is `3 * 128 + 16 * 4 = 448`. The leaf
annotation says 384 because it used the intermediate width. The store
reads `[448, 480)` and `[576, 608)`. Using the bounding interval would
invent a read in the gap.

**Mat extract.** In `test_terminal_mat_slice_pairs`, for the tested INT8
layout, the final 32 rows of a 96 × 64 panel occupy two stripes. Binding
`k = 2` for a source row of `32*k` gives `(2048, 2, 3072, 1024)`.
The result can fill a whole Right tile while the Mat read stays partial.
For a refill writing `[0, 3072)` relative to B, the two candidate pairs are
`([2048, 3072), [0, 3072))` and `([5120, 6144), [0, 3072))`. With A at
0 and B at 3072 only the second pair overlaps.

## From access facts to placement

The [reuse recognition principles](dsa-rp-recognition-principles.md)
describe how to test whether a hazard would introduce a new wait.
For candidate bases, disjoint possible sets rule out a byte conflict.
Intersecting guaranteed sets prove shared bytes on a feasible visit.
Otherwise byte overlap is unresolved. A partial overlap cannot establish
a full overwrite. Preserve paired windows from the same execution together.
Crossing ranges from unrelated iterations can invent a hazard. If expanding
a witness exceeds the bound, skip it in full.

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
