# AutoLayout operation costs

AutoLayout attaches operation prices to the selected target. The backend supplies
family handlers and optional exact-opcode handlers. Extraction records the
physical operands, the lowering recipe, and the owner of each charge. It
freezes prices after mutable Vec layouts, split gathers, and layout domains
have been finalized. The solver and the Vec capacity repair use the same
frozen prices.

Core prices apply per invocation. Local adapters stay on the configuration
that uses them. A shared adapter is charged once per materialization, with
the invocation and reuse policy at its value. Explicit conversion overrides
retain precedence for materializable conversions. A source or profile miss
preserves the analytical price and the legal configuration.

## Vec-to-Mat capabilities and price coverage

The backend declares plain NZ, row-plus-one NZ and flat transfer support for each endpoint. Explicit AIV insert and unsplit FIFO use separate checks. Split FIFO validates both lane windows. Split gather provides the automatic IR adaptation and checks its permitted pitches against the split FIFO that emits the transfer. Register producer discovery checks the producer's supported dtype, address mapping and use pattern independently of prices. The same logical candidate must also pass the endpoint check. These native routes continue to cover FP16 and BF16. MX FP8 staging has its own capability.

A whole-byte native panel has `32 / dtype.GetByte()` columns. Short single-panel ND inserts can remain legal when they cannot form an NZ box. Extraction checks box geometry before constructing an NZ tile and records the separately accepted repack pitches. Storage validation also checks the target and known geometry.

The calibrated protocol and configuration keys remain unchanged. A component or profile miss preserves the legal recipes and pitches. A register route without a matching component price uses the same-pitch analytical estimate. A separate whole-route comparison can still break a tie. Full-route measurements may still place an adapter charge on its consumer or share it across uses under the existing pricing rules.

The FP16 64×64 column-multiply probe retains plain and padded repacks and plain and padded direct writes for dynamic trips and at 15, 16, 64 and 65 iterations. The current ordinal preference applies at 16 and 64. Widths 144 and 160 also retain all four recipes at 48 iterations. The profile ends at 144, so the 160 case receives an estimate. These boundaries are coverage information and the compiler uses the existing coefficients.

## PTO-ISA fit coverage

| Target | Families available to the probe | Required evidence |
| ------ | ------------------------------- | ----------------- |
| A5 | Dense pointwise `TADD`, `TMUL`, and `TEXP` | Matching input and output descriptors and a known VF row-loop choice |
| A5 | `TCOLEXPANDMUL` | Full-width data and a matching one-row carrier, with a profile for the emitted row-loop choice |
| A5 | `TCVT` | Matching source and destination geometry, dtypes, rounding, and saturation |
| A5 | `TTRANS` | A calibrated dense scatter direction with matching source and destination pitches |
| A2/A3 | `TMUL` and `TEXP` | Full dense FP16 or FP32 tiles and the pinned width predicates |

The snapshot is drawn from the runtime PTO-ISA pin. A5 FP32 column-expand
multiply has distinct prices at 16×64 and 32×32. The FP16 multirow
`wy_fast` instruction emits a row loop and the pinned FP16 fit covers a
different implementation. The native MTP `TCVT` emits RINT with saturation
off and the corresponding pinned BF16 destination curve requires saturation
on. Positive-work curves that evaluate to zero are treated as invalid.

A runtime valid-shape edit invalidates the original window proof for its Vec
backing and aliases. A pending multi-stage software pipeline can change the
emitted valid-column type. Both conditions produce a lowering-information
miss for the affected native queries.

The unmodified compiler objective uses the existing analytical prices. In the
comparable-price experiment, a native core changes price only if its legal
configurations have a common comparison basis and it has no fused producer
peer. A shared transpose can change price when both directions have comparable
fits. Private adapters contribute their existing charge even when a core
price changes. The probe shows their shadow results.

## Split FIFO pitch

The measured FP16 split-gather preference compares the two native repacks
for a dense FP32→FP16 RINT/OFF cast with 64×128 Vec lanes and a 128×128 NZ
Mat destination. The producer and the gather must execute in the same domain
with equal invocation scopes. AutoLayout prefers row-plus-one before plain NZ
when the two native repacks have equal prices. The preference comes from a
whole-leaf paired comparison on Ascend950PR and is used as candidate order.
Register writers, explicit calibration overrides, and capacity constraints
retain their own behavior.

## Reproduce the probe and parity checks

With unit testing enabled, build `auto_layout_solver` in the existing build
directory. The probe takes serialized pre-AutoLayout IR. Its diagnostic rows
identify an operation and candidate index or a value and directed layout
pair. They expose the operands, ownership, evidence, profile revision, and
legacy, shadow, and active prices.

```bash
cmake --build build --target auto_layout_solver --parallel 2
build/tests/ut/cpp/auto_layout_solver before.msgpack --backend a5 --dump-operation-costs
build/tests/ut/cpp/auto_layout_solver list-vec-to-mat before.msgpack \
  --apply-comparable-operation-costs --write-priced-ir after.msgpack
```

For maintenance, use a local PTO-ISA checkout of
`01439aa71c1affc1751d60efa55324978bcfc533`. The generator verifies the runtime
pin and digests of the source tables and evaluator code used to derive the
matching predicates. Normal source and wheel builds use the checked-in
snapshot without configuring the upstream checkout. The optional reference
target needs a host compiler with C++23 support and the two upstream generated
formula headers.

```bash
python scripts/generate_pto_operation_costs.py --check "$PTO_ISA_CHECKOUT"
python "$PTO_ISA_CHECKOUT/include/pto/costmodel/a5/formula_costmodel/gen_formula_params_header.py"
python "$PTO_ISA_CHECKOUT/include/pto/costmodel/a2a3/formula_costmodel/gen_formula_params_header.py"
cmake -S . -B build -DBUILD_TESTING=ON -DPYPTO_PTO_ISA_COST_REFERENCE="$PTO_ISA_CHECKOUT"
cmake --build build --target pypto_pto_operation_cost_reference_test --parallel 2
ctest --test-dir build --parallel 1 --output-on-failure -R 'pypto_pto_operation_cost_.*_test'
```

Omit `--check` to regenerate the checked-in coefficient subset. When the pin
changes, review the scoped matching predicates, refresh the source digests,
and run differential parity before using the updated snapshot.

### Compare compiler revisions

Use the same pre-pass input, backend and pricing mode on each revision.

```bash
build/tests/ut/cpp/auto_layout_solver before.msgpack --backend a5 --dump-parity \
  --time-parity --write-priced-ir selected.msgpack > parity.tsv 2> timing.tsv
```

`--dump-parity` writes deterministic TSV records with a `#` header per record
type. It includes ordered configurations, full-precision prices and included
issue, private conversions, solver selections, shared conversions, objective
components and Vec capacity. `--time-parity` sends extraction and solve times
to stderr. The default runs DP, greedy, greedy FM and automatic selection.
`--solver-mode auto` restricts output to one solver. Writeback uses that
solver, or automatic selection when all run. Use a fresh output path.
A blocked result retains its provisional assignment and reason in the TSV
and skips serialization. A DP limit can yield a rejected result without an
assignment. Check the `result` status before consuming the file.

Compare default, `--shadow-operation-costs` and
`--apply-comparable-operation-costs` separately. Use `--vec-capacity-bytes`
to lower the region limits for a capacity test.

### Explain an A5 handoff decision

```bash
build/tests/ut/cpp/auto_layout_solver explain-vec-to-mat before.msgpack \
  --write-priced-ir after.msgpack
```

The explanation has its own deterministic TSV schema. It includes handoffs
discovered before operation construction so a missing recipe has a reason
even when no solver configuration can describe it. The existing
`list-vec-to-mat` schema is unchanged. `legal-estimate` keeps an eligible route
on its analytical or extrapolated price. Read `price_source` and
`objective_tiebreak` for the evidence behind each choice. A capacity or cost
reason compares the candidate with the selected layouts and configurations
at the other sites held fixed. Use `--vec-capacity-bytes` to cap each modeled
Vec region during this probe. `--apply-comparable-operation-costs` enables the
optional lowering-matched provider.

`verified-ir` checks the written handoff and physical pitch in the rewritten
IR, or the linked Mat move, transpose view, and Right move for MX. Later
lowering and executables require separate checks. `backend-or-baseline`
identifies a selected incumbent without a native rewrite to verify.
`blocked` means the assignment failed the writeback gate, so the probe
does not emit a rewritten program.

On A5, a balanced MTE2→V flag pair in a separate AIV loop suppressed PTOAS
autosync for the whole generated Vector function. The compiled case lost both
the normal MTE2→V and V→MTE3 dependencies and the reuse fences. AutoLayout
therefore retains the exclusion when an AIV handoff shares a core with
manual flags. It can admit ordinary producer-pitch choices when all flags are
adjacent static Cube-owned pairs in top-level flag-only loops and there is no
other authored pipeline control. The handoff must be an unsplit, single-use
Vec→Mat move with a supported endpoint and full static extents. Mixed
expansion uses the same Mat slot, pop descriptor and Cube consumer ordering
in this case. The 64×64 FP16 compile check preserved the AIV fences and
produced an identical Cube binary for the Cube-only MTE2→MTE1 pair. MX views,
register rewrites and explicit or split transports retain their manual
synchronization guards.

### Inspect cross-core pipe storage

```bash
build/tests/ut/cpp/auto_layout_solver explain-vec-pipe before.msgpack
```

For a proved unsplit on-chip pipe, AutoLayout and mixed expansion use the
same maximum over both directions' transfer boxes and the same transport
and local depths. Producer pitch changes and the MX RHS descriptor transpose
preserve the payload byte count. Each consumer has one ring with the common
slot size. C2V consumes Vec and V2C consumes Mat. A Vec pop and its views
borrow ring storage. Explicit reservations use the aligned end of the
reserved range, including its base, when the consumer side is known. Split
or implicit transports with unresolved geometry report `unknown`.

`vec_peak_bytes` is the solver's modeled liveness peak. It includes the
ring, materialized copies, private scratch, and padding. A modeled overflow
is inconclusive for the unchanged allocation because later memory reuse can
place values in the same buffer. `vec_min_bytes` gives a separate lower bound
from the reservation, proved live Vec allocations, and any simultaneous
allocations that the backend requires to be disjoint.
The solver retries layout-dependent conversions that exceed capacity.
`proven-overflow` rejects writeback when the shared lower bound exceeds Vec
capacity. The stdout-only `list-vec-to-mat` can still display its provisional
choice in that case. The final allocator remains authoritative.

For the A5 DeepSeek indexer, N=128 uses a 131,072-byte C2V ring. The
263,168-byte modeled peak exceeds the limit, while the PyPTO allocator
placed the selected route in 231,232 bytes. At N=160 the 163,840-byte ring
and disjoint BF16→FP32 cast buffers already require at least 286,720 bytes.
The selected route reached 287,648 bytes in the allocation trace. Both N=160
RHS variants share this lower bound and exceed the 245,760-byte Vec capacity.

<a id="proposed-revision-of-autolayout-pricing"></a>

## Operator pricing architecture

AutoLayout chooses a legal implementation for each operation on its physical
operands. The [A5 survey decisions](auto-layout-implementation-plan.md#which-findings-belong-in-autolayout)
keep memory space per value, one output per modeled operation, scheduling,
synchronization and L0 tiling fixed. The solver consumes numerical prices.
Extraction owns the information needed to compute them.

### Why start with row expansion?

At `69912240a` the optional backend query already saw each surviving
configuration. The old `extractor.cpp` recorded one analytical core price
for the group when collecting operation costs.

```cpp
pricing_->RecordCore(op_id, rhs, std::move(slots), configs.front().op_cost_cycles,
                     !pending_pipeline_lowering_);
```

`operation_prices.cpp` replaces a component by adding
`estimate.cycles - record.legacy_cycles` to the candidate total. With the old shared
base, analytical cores of 64 and 48 would give the wrong result when replacing
the second with 40. Subtracting the first base would give 24. Reversing the
order would move the error. The replacement now uses each candidate’s own
analytical core.

In the A5 Qwen `gdn_layer` capture, `chunk_o.op_185` runs FP32
`tile.row_expand_add` 48 times on a 64×128 matrix. Both alternatives survive.
Both miss the profile and cost 64 analytical core cycles per invocation.
The archived selected `TROWEXPANDADD` consumes the compact column.

| Second operand | Logical shape | Physical shape | Additional work |
| --- | --- | --- | --- |
| `ColMajorFlat` | 64×1 | 64×1 | None |
| `RowBcastFlat` | 64×1 | 64×8 | One shareable expansion and 2,048 bytes of Vec storage |

The default remains 64 and 64. For a **synthetic** crossover, give the compact
and expanded cores 20 and 12 cycles, and the shared expansion 12 cycles.
For one invocation with common work omitted, one reader picks compact
(20 vs 24). Two readers pick expanded (40 vs 36, mixed 44). The writer
must materialize one `tile.row_expand` and reuse its SSA result. Two private
expansions would cost 48 and reverse the decision.

### Cost ownership and solver contract

| Work | Charge | Guard against double counting |
| --- | --- | --- |
| Core | Once per selected implementation and invocation | Replace only its own component. Keep zero-cost views. |
| Private adapter | On the executing configuration at each use | Preserve local input conversions and the native load output. Remove shared ownership when a repack becomes private. |
| Shared conversion | Once per value and target layout in a legal reuse scope | Use `EstimateConversionCost` and the existing invocation multiplier. Keep materializability checks and custom override precedence. |
| Vec→Mat | Each actual transfer | Sharing one packed copy still leaves two transfers for two readers. Keep the lane transfer for split FIFO. |
| Exclusive register writer | Common producer charge plus the existing relative route contribution | A whole-route contrast cannot supply an instruction latency. Preserve the nonnegative normalization of unsplit alternatives. |
| Shared register writer | Producer factor carries one same-pitch estimate after conversion pricing | No standalone repack on a direct write. Readers still pay for transport. |

For example, with a common multiply of 100, a private repack of 60 and
transport of 20, the native route costs 180. A direct multiply of 130
costs 150 overall. Its handoff owns the difference of 30 and transport of
20. These are synthetic cycles for an exclusive, equal-frequency use.

Freeze one finite, nonnegative total and its included issue cost per
configuration. `OperatorConfig::RepeatedCost` remains
`effective * total + (invocations - effective) * issue`. For total 100,
issue 4, eight invocations and two effective invocations, expect 224.
Keep `OperatorCostMultiplier` and `ConversionMultiplier` in `model.cpp`.
`IndexedProblem`, capacity repair and independent objective recomputation
must agree without querying the IR or backend during search.

### From an operation to a solver price

Paths below are relative to `src/ir/transforms/auto_layout/`. An analytical
formula describes an implementation. A backend profile supplies optional
evidence about a matching instruction or route. Neither changes legality.

1. **Enumerate.** In `extractor.cpp` bind a typed `AnalyticalFormula` to the
   operation. Keep invariant work shared across its configurations. Each
   candidate carries its layouts, source requirements and implementation
   details. `RhsTransposeRoute` distinguishes a physical Vec transpose from
   a Mat view even when the external layouts agree. For a load,
   `ResolveLoadAddressing` establishes eligibility and NZ burst counts.
   A projected source and a transferred partition may differ from the
   solver's allocation shapes. Keep their descriptors alive through pricing.
2. **Resolve local changes.** Preserve the private adapter geometry when a
   backing must retain its layout. Use `ExecutionInputLayout(slot)` for
   the operand consumed by the instruction and `local_vec_load_layout`
   for a load's native result. If `FinalizeSplitGathers` replaces a generic
   gather, replace its formula too. Retaining the old formula overwrote
   the route price and switched `chunk_o` and `chunk_h` to direct writes
   during the migration.
3. **Evaluate.** `FinalizeOperationPrices` in `extractor.cpp` calls
   `EvaluateAnalyticalPrices` in `operation_prices.cpp`. It computes invariant work once, then
   evaluates each implementation and adds its private adapters in operand
   order. This runs with diagnostics disabled. `EstimateVecAdapterCost` prices
   a validated private adapter at the executing instruction. The solver checks
   its storage there. Only shared conversions use the free bytes at the
   producer's copy site. For a 64×256 FP32 private transpose, moving the
   last use of another tile across the source definition leaves the 512-cycle
   adapter unchanged if that tile dies before the transpose.
   Compute the totals before
   sanitization so the declared-layout fallback retains the pre-filter
   minimum, with zero when no finite minimum exists. A fallback has no
   identified native implementation and cannot use a discarded candidate's
   profile. Rebind shared native producer clones separately.
4. **Resolve evidence.** With diagnostics enabled, keep each core price
   attached to its configuration through filtering. A transient
   `price_recipe_index` identifies a core or handoff record and is cleared
   before the solver sees the instance. The existing `OperationCostRegistry`
   handles optional instruction estimates. Exclude workspace operands.
   Preserve validity, strides, dtype, rounding, saturation and row-loop facts.
   Shadow mode reports only. Comparable mode requires full peer coverage,
   component scope, a common nonempty basis, valid cycles and included issue,
   and no fused peer. Preserve analytical costs for the group on a miss.
5. **Finalize shared work.** Matched flat transpose prices require both
   directions. Custom overrides retain precedence on legal conversions.
   Price a shared register writer only after conversion prices are available.
   Preserve `OperatorCostMultiplier` and `ConversionMultiplier` in `model.cpp`.
   The solver, capacity repair and independent objective evaluator use the
   same totals.

**A5 handoffs.** `PriceVecToMatRoutes` in `vec_to_mat_cost.cpp` needs the
complete candidate set, including the force and override settings. It orders
ties and can determine a shared pitch. Keep its owned `VecToMatCost` results
while the borrowed site and candidate descriptors are live. A private
repack already included in the route incurs no other adapter charge.
A repack privatized during mutable cleanup is added once, after the original
route total. The split direct route retains its separate lane transfer.
Whole-route ranking and component price replacement keep separate guards.

### Regression checks

| Package | What the tests protect |
| --- | --- |
| P1.0 | `--dump-parity` records full-precision costs, assignment, conversion owners, capacity and rejection reasons. Timings are separate. |
| P1.1 | Unequal bases 64/48 survive permutation and pruning. Replacing 48 by 40 with a private adapter of 7 gives 47. A sanitized 4×8 carrier keeps its four-cycle baseline. |
| P1.2 | Pointwise, cast, broadcast, reduction and view formulas retain their original arithmetic. Cover zero-cost views, local VBRcB, workspace exclusion, profile misses, incompatible evidence and fused peers. |
| P1.3 | A split NZ load preserves its included issue cycles. MX RHS alternatives retain distinct scratch bytes and prices. Projected weights and additional stores preserve their source and destination geometry. |
| P1.4 | Explicit insert, unsplit FIFO, split FIFO and split gather keep transfer multiplicity. Check shared and private repacks, register writes, forced subsets and padding-only overflow. |
| P1.5 | Check every formula binding and repeat all solver, storage, writeback and generated-code comparisons. |

`tests/ut/cpp/auto_layout_solver_test.cpp` enumerates the crossover and
compares exact DP, indexed cost and independent recomputation at 2,047 and
2,048 bytes of conversion headroom. `tests/ut/cpp/auto_layout_pass_test.cpp`
uses an immutable local FP32 `row_max` column and one or two live adds in
one scope with equal multiplicities. The test registers synthetic
`pto.trowexpandadd` component estimates with one basis and sets these fields
before A5 extraction.

```cpp
model.vec_row_expand_issue_cycles = 8;
model.vec_elements_per_cycle = 128;
model.use_comparable_operation_costs = true;
```

On A5 `EstimateVbrcbCost` returns zero, so expansion costs
`8 + 64 * 8 / 128 = 12`. Default issue 4 gives a one-reader tie.
The writer check requires both expanded adds to consume the same SSA value.
The unequal analytical test separately catches first-candidate substitution.

### Replay and calibration boundary

**P1.0 baseline.** The full-precision replay at `69912240a` plus the probe
uses 20 saved model and control inputs, five indexer widths (32, 64, 96, 128,
160), reordered N=128, two authored A2/A3 ND↔DN transposes, an explicit four-reader A5 insert at
15 iterations, 33 native-producer, synchronization and MX cases, and two
partial windows. Across 64 inputs the probe reported 2,736 configurations
per pricing mode. Two runs agreed on all 192 dumps and on available automatic
writebacks. Summing selections and conversions independently recovered the
reported objectives for all four solver modes. Each pricing mode had 63
feasible inputs and one blocked indexer. Comparable pricing changed
65 candidate totals and left the selected configurations unchanged.

The machine-local `build_output/operator-pricing-baseline/p10/` directory holds `inputs.sha256`,
`record.txt`, full dumps under `replay/`, 78 forced alternatives under
`forced/` and representative PTO and kernel sources under `codegen/`.
The checkout used runtime `9302b0346`, PTO-ISA `01439aa71`, PTOAS 0.80
and PyPTO-Lib `77d40edbc`. These are compiler comparisons. No device timing
is inferred from modeled cycles.

**Phase 1 acceptance.** On the same 64 inputs the final compiler matched the
P1.0 baseline in all 192 runs. The comparison includes full-precision
candidate prices, included issue, configuration order, assignments, conversion
ownership, objective components, modeled peaks, capacity outcomes, diagnostics
and available automatic writebacks. The oversized indexer stayed blocked.
The 78 forced route outputs also matched. Generated code comparisons covered
the ordinary explicit insert, `wy_fast` and `chunk_o`, ten forced variants,
both authored A2/A3 transpose directions and 15 weight projection and loop
cases. The forced variants confirmed that the explicit insert shares one
repack across four writes. The direct register writers remove two repacks in
`wy_fast` and one in `chunk_o`.

The final run passed all 10 CTests and 287 Python tests across AutoLayout
and A5 mixed-kernel expansion. The comparisons matched 38 PTO files and
23 generated kernel C++ files byte for byte.

For the local `-O0` build, two default-mode sweeps summed to 336–341 ms of
extraction before and 341–342 ms after. Automatic solve time summed to
46.0–46.3 ms before and 46.6–47.1 ms after. These separate runs on a
shared host are a check for large regressions. Small differences remain
unresolved. The local `p15/` archive holds the final dumps and generated
sources. The replay driver and comparison scripts are under the archive's
`tests/benchmarks/` directory.

**Phase 2** added a [measured FIFO preference](a5-vec-to-mat-calibration.md#fp16-fifo-calibration)
for specific 64×144 FP16 writers. All four route prices and the shared
conversion charge remain available. The probe reports `padded-register`
separately from the analytical price. The unmatched MTP saturation-off
cast and multirow FP16 operation profiles still use their fallbacks.
