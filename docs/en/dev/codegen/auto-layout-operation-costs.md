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

The calibrated protocol and configuration keys remain unchanged. A component or profile miss preserves the legal recipes and pitches. A register route without a matching price uses the same-pitch analytical comparison and receives no measured speed preference. Full-route measurements may still place an adapter charge on its consumer or share it across uses under the existing pricing rules.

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

## Proposed revision of AutoLayout pricing

This is a migration plan. The sections above describe current behavior.
Keep the layout objective, the solver, and the writer contracts stable.
Limit the work to choices of layout and the implementations that realize
them. Hold scheduling, pipelining, and L0 tiling fixed.

### Who pays for each operation?

| Work | Owner in the objective | Example |
| ---- | ---------------------- | ------- |
| Core implementation | One selected configuration per operation | Multiply with a particular input and output layout |
| Private input or output adapter | The configuration that executes it | Repack a mutable read at each use |
| Shared conversion | One materialization per value and target layout in its reuse scope | Two consumers read one packed copy |
| Vec-to-Mat transfer | Each handoff | Two consumers still issue two transfers |
| Fused producer difference | Once on the exclusive handoff, relative to the common producer charge | Write padded NZ directly in the producer |

For a synthetic single-use example, hold pitch and transfer fixed. A flat
multiply costs 100 cycles, a private repack 60, and a transfer 20. The
native route costs 180. A direct NZ multiply priced at 130 gives 150 in
total. If the common 100 is already on the producer, the direct handoff
owns 30 plus 20. At 170 for the direct multiply, native wins 180 to 190.
These numbers test accounting. A measured route difference by itself
cannot establish any of the component latencies.

### Proposed internal interface

Today `src/ir/transforms/auto_layout/extractor.cpp` records one analytical
core price for the operation, as illustrated by this abbreviated call.

```cpp
pricing_->RecordCore(op_id, rhs, std::move(slots), configs.front().op_cost_cycles,
                     validity_lowering_known);
```

Replace the shared scalar with a recipe per candidate. Use the existing
`OperationCostQuery`, `OperationPriceAttempt` and `OperationCostRegistry` in
`include/pypto/backend/common/operation_cost.h` for optional estimates.
The following sketch belongs in `operation_prices.h` beside the extractor.

```cpp
struct CandidatePrice {
  double core_cycles;
  double private_input_cycles;
  double private_output_cycles;
  double handoff_cycles;
  double issue_cycles;  // Already included in the total.
};

CandidatePrice PriceConfiguration(const LayoutCostModel& model,
                                  const OperatorConfig& config,
                                  const PricingRecipe& recipe);
```

`PricingRecipe` identifies the implementation, operand slots, analytical
work, and any exclusive producer binding. Keep it attached to the candidate
through pruning and reordering. Resolve physical operands after mutable
layout and split FIFO cleanup. Use stable value keys or owned facts for
deferred pricing. The current `VecToMatSite` borrows references and
`VecToMatCandidate::stores` borrows a pointer.

Resolve comparable alternatives as a group before committing prices.
Keep source, scope, miss reason, and comparison basis available to the
probe. Sum the first four fields into `op_cost_cycles` and preserve
`issue_cycles` for `RepeatedCost`. Continue to price shared conversions
through `LayoutProblemInstance::EstimateConversionCost`. The solver,
capacity repair, and objective recomputation must see identical prices.
Keep detailed diagnostics optional and index recipes in one traversal.

### Implementation sequence and acceptance criteria

Source paths below are relative to `src/ir/transforms/auto_layout/`.
Line numbers refer to the working tree based on `c9d5612`.

1. **Record the baseline.** With `tests/benchmarks/auto_layout_solver.cpp`
   (lines 62 and 476), replay the same pre-pass inputs in default,
   diagnostic, and comparable-price modes. Save the working diff, including
   new sources, and the toolchain revision. Capture legal candidates, order,
   costs, assignments, peak UB, and emitted code. Include A2/A3 authored
   layouts, A5 `wy_fast`, `chunk_o`, MTP, and a multi-consumer explicit insert.
   Diagnostic mode must leave the default assignment unchanged.
2. **Migrate one operator family.** In `extractor.cpp` (3998, 4359, 4408,
   5407, 5528) and `operation_prices.h/.cpp` (RecordCore, FreezeOperator,
   Freeze), separate mandatory analytical pricing from optional profile
   collection. Start with `tile.row_expand_add`. Keep the current equal
   base estimates for compact and expanded inputs. A synthetic provider
   must be able to change either price independently. Give the fallback
   configuration created by `SanitizeInstanceInvariants` (5104) an explicit
   baseline recipe before removing early estimates. Compare against step 1.
3. **Move the remaining estimates.** Migrate pointwise, cast, reduction,
   transpose, load, move, store, and matmul by family, retaining existing
   formulas. Record private adapters during cleanup (2664–2681) and charge
   them once at finalization. In `model.cpp` (282, 832) preserve issue and
   invocation scaling, legal conversion overrides and reuse. A profile miss
   keeps the analytical estimate. Preserve legitimate zero-cost views.
   Remove superseded inline calculations after parity for each family.
4. **Integrate A5 producers.** In `extractor.cpp` (3592–3635) and
   `vec_to_mat_cost.h/.cpp` (ApplyProducerContrast, PriceVecToMatRoutes),
   preserve existing, repack, and register recipes with their pitch and
   protocol. Keep the existing direct-write eligibility, source constraints,
   tie order, and padded allocation lifetime. Preserve the calibrated
   comparison as a group. Never add a second repack or price only the native
   core of a fused comparison. Check `writer.cpp` (483, 1831) against the
   selected recipe. A general NZ result available to arbitrary consumers
   would require separate proof of alias, lifetime, and sharing semantics.
5. **Evaluate calibration separately.** Require parity in each baseline
   mode before changing prices. For new profiles, compare emitted operands,
   dtype, saturation, and row loop. Keep unmatched MTP and `wy_fast` cases
   on their fallback. Freeze predictions for changed assignments and inspect
   forced alternatives. Use TaskQueue for all device work. On fresh inputs
   validate outputs and guards, then report selected time divided by fastest
   legal time, paired uncertainty, and peak UB. Report unchanged assignments
   separately from measured improvements.

Extend `tests/ut/cpp/auto_layout_pass_test.cpp` (309, 2522) to check
incomplete profile groups, reordered candidates, private adapters, and the
synthetic crossover. In `tests/ut/cpp/auto_layout_solver_test.cpp` (534,
1127, 1193, 1536) check one shared copy, repeated transfers, invocation
counts, and a UB limit that excludes only padding. Recompute tiny objectives
by enumeration. Run the pass, solver and backend extension CTests and
`tests/ut/ir/transforms/{test_auto_layout_vector,test_expand_mixed_kernel_a5}.py`.
Check for one repack on the native path and none on the direct path at
the chosen site. Track compile time and candidate counts across the replay.
