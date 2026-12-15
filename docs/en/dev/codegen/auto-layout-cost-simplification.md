# Simplifying AutoLayout costs on A2/A3 and A5

**S0–S6 completed.** The plan below records the baseline and the original
proposal. Extraction uses typed helpers returning scalar prices or a
`LoadPrice` pair and retains an analytical fallback. The treewidth DP
and its interface are unchanged. See the [implemented cost model](auto-layout-operation-costs.md)
and [device validation](a5-vec-to-mat-calibration.md#final-model-and-independent-validation).

**Implementation plan.** Baseline `native-auto-layout-a5-calibration` at
`5ce31d8c676eaf1c4644c3647bbe8b3fa2d93a2d`. Line numbers refer to this revision.
Use `native-auto-layout` at `38d07a430` as the reference for simple analytical
prices. Retain the broader [legal choices](auto-layout-implementation-plan.md)
and storage proofs.
The [current cost documentation](auto-layout-operation-costs.md) and
[calibration studies](a5-vec-to-mat-calibration.md) track the implementation and earlier baseline.

**Decision.** One optimization problem, two sets of target capabilities and
coefficients. A producer can write one of several layouts. A consumer can
read one of several layouts. A conversion pays for a real intervening copy.
The existing treewidth DP chooses compatible implementations.

**Fixed boundaries.** No edits to `solver.cpp`, solver headers, tree decomposition,
search, objective, tie handling, capacity repair or their semantics. Keep
tiling, schedules, synchronization, memory spaces, numerical semantics and
external contracts fixed. No new pass, public option, IR kind, Python binding
or stub. Joint AutoTileL0 selection and FIXPIPE fusion are separate projects.

## What should change a decision?

For a fixed computation, minimize the sum of the chosen operator costs and
the costs of distinct materializations. Keep the existing invocation, reuse,
issue and steady-state rules. Subtracting the same *effective* cost from
every alternative leaves the optimum unchanged. Keep absolute estimates for
diagnostics and avoid negative or artificially rebased cycle costs.

| Example | Original model at `38d07a430` | Design decision |
| --- | --- | --- |
| Equal-size pointwise add | `extractor.cpp:3438–3474` takes the largest element count divided by Vec throughput | All equivalent implementations can share this price. Model a difference only when execution changes. |
| Fixed L0 matmul | `model.cpp:494–506` counts dtype-dependent K blocks and 16×16 output blocks | Preserve the current target MAD parameters. Charge operand moves at the moves. |
| Physical Vec transpose | `model.cpp:588–610` uses fixed overhead plus read and write bytes divided by bandwidth | A legal metadata view costs zero. Keep workspace and physical validity checks. |
| Direct NZ versus flat producer | The A5 branch compares complete routes and sometimes uses list order | Give each producer its own implementation cost. Apply the ordinary conversion rule to the resulting value. |

The paths above are under `src/ir/transforms/auto_layout/`. Under the original
defaults, a 64×64 FP16 add costs 4096/128 = 32 cycles, an FP16 64³ MAD
costs 21 + 4³ = 85, and a physical transpose costs 2×8192/256 = 64.
These illustrate accounting. They are neither target measurements nor
acceptance thresholds. Repricing an invariant add cannot improve selection.

## Target contracts

Bind the existing `AscendLayoutSpec`, `AscendL0Spec` and `AscendTargetSpec`
once in `LayoutCostModel::SetBackend` (`model.cpp:406`). Keep shared formulas
in the model. Put rates, instruction capabilities and descriptor restrictions
beside the target implementations in `include/pypto/backend/ascend/ascend_layout_spec.h`
and `src/backend/ascend/ascend_layout_spec.cpp:139–403,737–764`.

| Contract | A2/A3 · Ascend910 | A5 · Ascend950 |
| --- | --- | --- |
| Ordinary operators | Existing 910 GM, L0, Vec and store parameters, Gap16 NZ addressing | Existing 950 rates, byte pitch addressing, strided Vec support and drain costs |
| Vec → Mat | Preserve the existing lowering and fallback, including actual copies. No 950-only producer or endpoint. | Check each endpoint separately. Explicit insert and unsplit FIFO can admit flat when the window permits it. Split FIFO and split gather require a proven NZ pitch. |
| Physical support | Retain native 910 transpose, broadcast and storage constraints | Preserve valid windows, panel mapping, both split lanes, MX Right orientation and scale groups, FIFO reservations and target UB limits |
| Missing timing | Finite analytical estimate from 910 facts | Finite analytical estimate from 950 facts, including previously unmeasured layouts |

No model names, exact benchmark shapes, reader counts or trip counts as
profitability switches. Shape, type, fanout and trip count affect real work,
bytes, alignment, reuse or legality. For every remaining restriction, record
the instruction, semantic or storage invariant and a positive and negative
test. Audit `nz_register_producer.cpp:596–655,760–811,1309–1379`, including
the FP16-only add guard, register width, cast mode, input origin and loop
limits. Check the FP16/BF16 mapping in `NativeVecToMatPanelColumns`
(`ascend_layout_spec.cpp:161–169`) independently of MX FP8 Right. A missing measurement never justifies a restriction. If emission is
unsupported, preserve the working implementation and identify the missing
lowering. Remove redundant guards when the proof covers the wider domain.
Do not broaden a lowering by deleting its correctness checks.

## One graph for the producer, repack and transfer

Consider this frontend fragment with two independent Cube consumers.

```python
v = pl.col_expand_mul(a, scale)
m0 = pl.move(v, pl.Mem.Mat)
m1 = pl.move(v, pl.Mem.Mat)
y0 = pl.matmul(m0, b0)
y1 = pl.matmul(m1, b1)
```

Today `extractor.cpp:4097–4168` attaches a combined recipe to the move.
`FinalizeSharedNativeProducers` at lines 5958–6038 clones a producer for
some shared cases. `operation_prices.cpp:707–719` uses price provenance to
add an equivalent repack charge. Replace this with the following choices
where the endpoint and producer proofs permit them.

| Factor | Inputs → output | Owns |
| --- | --- | --- |
| Native producer | Flat, Flat → Flat | Native arithmetic and its normal output write |
| Register producer | Flat, Flat → NZ(p) | Actual register implementation, including its stores |
| Materialized conversion | Flat → NZ(p) | One TMOV per distinct materialized copy |
| Transfer | Flat or NZ(p) → Mat | One actual insert or FIFO transfer and required local work |

Here `p` is plain or RowPlusOne. A direct producer replaces the native
implementation in full. A consumer requiring the producer's layout pays
zero conversion. An NZ demand on a flat result creates a pack. Preserve
the native producer when only the conversion is legal. Never invent a
reverse NZ → flat adapter solely to enable a fused writer.

The table uses illustrative cycles per iteration for a fixed pitch and equal invocation counts.

| Two readers | Arithmetic including stores | Copies | Transfers | Total |
| --- | ---: | ---: | ---: | ---: |
| Flat with one shared pack | 32 | 48 | 2 × 32 | 144 |
| Register producer | 50 | 0 | 2 × 32 | 114 |
| Register producer with more expensive stores | 90 | 0 | 2 × 32 | 154 |

With a register price of 50 the direct implementation wins. Changing only
that price to 90 selects the shared pack. The break-even value is 80.
At equality accept either feasible optimum. With two independent private
copies the native path instead costs 32 + 2 × 48 + 2 × 32 = 192.
For different pitches charge one copy per demanded representation when
sharing is valid. Two pushes remain two pushes. A value reused across a loop
must use the real producer and consumer invocation counts.

### Encoding with the existing solver

Use ordinary `OperatorConfig` input and output layouts. Preserve the existing
source constraint and storage fields where needed. Each row below describes
the source slot of one transfer. Keep the original slot number for insert.

| Transfer variant | Produced layout required | `input_layouts[slot]` | Local conversion | Transfer executes on |
| --- | --- | --- | --- | --- |
| Direct NZ writer | NZ(p) | NZ(p) | None | NZ(p) |
| Shared repack | Flat | NZ(p) | None | NZ(p) |
| Private repack | Flat | Flat | (slot, NZ(p)) | NZ(p) |
| Direct flat | Flat | Flat | None | Flat |

Use `required_source_input` and `required_source_layout` for the hard
producer constraint in coupled groups. Distinguish the first two rows even
with identical execution layouts. Only the direct case carries the direct
rewrite witness. Preserve already packed authored inputs as ordinary compatible
transfers without a producer rewrite. Keep `vec_to_mat_source`, the writer
binding, `register_padding_begin` and the reader count for their current
lifetime and emission roles. Do not set `preferred_shared_repack` on migrated
values. Its presence activates a solver-side grouping rule and suppresses
the copy price in `model.cpp:832`. Verify these fields against the unchanged
solver reads at lines 530, 666, 920 and 2529–2584.

A shared copy requires a dominating source, compatible execution domain,
no intervening mutation, legal placement and a lifetime covering its users.
A branch-local conversion stays private. A direct rewrite requires compatible
uses of the entire produced value. Intersect the supported pitches across
readers. If a remaining flat use cannot be satisfied, keep the native producer.
A split gather must preserve both lane windows and its joined allocation.
Count padding once over the real lifetime, separately from bytes actually
written. Keep original loop-carried, alias, scratch and pipe reservations.

**Representability gate.** First trace native single and shared producers,
explicit insert, outlined VF stores and split joins from IR through the graph
to writeback. Some have no independent producer node. For a proven exclusive
opaque VF use an existing local implementation alternative on its owning
operation and charge only work it actually owns. If a standalone factor would
duplicate a producer or lose lifetime information, retain the proven local
encoding and document the exact boundary. Never introduce a second optimizer
or silently lose an existing legal route. A failing representability test
blocks migration of that case and requires an extraction or lowering design
review. It does not authorize solver changes.

## Minimal pricing interface

Use existing types and the extracted operation's implementation facts. The
following proposed internal C++ signature illustrates the intended boundary.
Keep the existing conversion method and the specific analytical helpers.

```cpp
// LayoutCostModel in include/pypto/ir/transforms/auto_layout/model.h
struct OperatorPrice {
  double cycles;
  double issue_cycles;
};
OperatorPrice EstimateOperatorCost(const LayoutProblemInstance& instance,
                                   const OperationNode& op,
                                   const OperatorConfig& config,
                                   const ImplementationFacts& facts) const;
double EstimateConversionCost(const ValueNode& value,
                              const LayoutSpec& source,
                              const LayoutSpec& destination) const;
```

This is an internal sketch. Forward-declare the instance and local facts or
keep the helper in `operation_prices.cpp`. Pass the typed op identity and
existing lowering facts directly during extraction. `ImplementationFacts`
denotes a borrowed view of the projected load, store path or VF plan when
needed. Do not add another registry or a persistent per-candidate catalog.
`OperationNode` alone carries a name, which is insufficient for dispatch.
Verify identical graph costs with and without writeback bindings. Where the
current load code returns both cycles and issue cycles, retain both fields
through freezing. Keep sufficient local facts for projected loads and split
partitions. For operators with identical layout signatures use the existing
lowering proof or a small implementation tag. Avoid looking up recipes by
strings, parallel catalogs or price-source flags. Keep private conversion
costs in the owning config and shared costs in the value table.

```cpp
// Before, shared direct writers borrow a repack price (simplified).
if (cfg.vec_to_mat_price_source == VecToMatPriceSource::SamePitchNativeEstimate)
  cfg.op_cost_cycles += instance.EstimateConversionCost(value, flat, cfg.output_layout);

// After, freeze one implementation and its private work (pseudocode).
const auto core = model.EstimateOperatorCost(instance, op, cfg, facts);
cfg.op_cost_cycles = core.cycles;
cfg.issue_cycles = core.issue_cycles;
if (cfg.local_vec_load_layout)
  cfg.op_cost_cycles += model.EstimateVecAdapterCost(instance.values.at(op.output), cfg.output_layout);
for (const auto& [slot, dst] : cfg.local_vec_conversions) {
  const auto& input = instance.values.at(op.inputs.at(slot));
  cfg.op_cost_cycles += model.EstimateVecAdapterCost(input, dst);
}
```

Use the validated local adapter price at the consumer or mutable load.
Shared edge restrictions and producer headroom in `model.cpp:788–816` do
not determine private scratch feasibility. Use the instance method
`instance.EstimateConversionCost` for graph demands, including overrides.
The new transfer core excludes any private copy charged by the loop above.
Apply each special input or output adapter exactly once, using its actual
operand and execution count. Preserve `RepeatedCost` and conversion overrides.
The sketch assumes private adapters execute once per invocation. Preserve
the current split or projected execution accounting otherwise.

Start with the existing analytical formulas for ordinary operations. For
register lowering count vector chunks, tails, arithmetic, conversion and
actual store instructions from the plan used for emission. For a pack use
setup plus (bytes read + bytes written) / effective bandwidth. For a transfer
use its existing transport, payload and addressing costs. Reserve padded
space even if padding lanes are never written. Use the target's throughput
fallback when a term lacks independent data. If two implementations remain
indistinguishable, leave equal prices. Require finite, nonnegative prices
and `0 <= issue_cycles <= op_cost_cycles` for every legal choice.

Fit only terms identifiable from isolated measurements. A dispatch-level
difference can validate a prediction, but cannot determine a store price.
Keep raw evidence, matching and confidence intervals in benchmark tooling.
Track changed relative costs and emitted decisions. Pipeline interactions remain a source of model error.

## Implementation sequence and acceptance gates

Each package should build and pass its own tests before the next starts.
Keep old and new outputs as separate artifacts. Isolate a failing package as a unit. Before each migration, review affected
winner assertions with their owners (Python vector tests at lines 132–172 and
C++ pass tests around 693 and 4056). Preserve semantic and resource coverage.
Agree on replacement tests before changing expectations. No permanent
runtime switch between pricing systems.

### S0 · Freeze the baseline and prove the encoding

- Capture the two target graphs before and after pricing using
  test-only structural snapshots. `--dump-parity` in
  `tests/benchmarks/auto_layout_solver.cpp:899–1126` only exposes the finalized
  graph. Compare structural projections under perturbed rates and generate
  PTO and helpers in separate frontend runs. Include input hashes,
  legal configurations, source requirements, physical bytes, effective costs,
  assignments, emitted PTO and device helpers. Inventory all existing force,
  override, dump and replay consumers before removing any interface.
- Add the two-reader example and single-reader control to
  `tests/ut/cpp/auto_layout_pass_test.cpp` and
  `tests/ut/ir/transforms/test_auto_layout_vector.py:132–210,308–342`.
  Build a tiny graph through existing C++ APIs and verify 114 versus 144,
  the 154 reversal, equality and an infeasible padded writer under tight UB.
  Check the best legal cost against an independent table of alternatives.
- Prove the current DP handles the proposed hard source and demand combinations
  before migrating extraction. Check all solver modes for feasible, consistently
  priced results. Heuristics need not find the DP optimum.

### S1 · Separate target legality from estimates (after S0)

- In the target specs above and `model.cpp:300–420`, separate capabilities
  from coefficients. Inventory every dtype, shape, loop and fanout condition
  in `extractor.cpp`, `nz_register_producer.cpp` and `vec_to_mat_cost.cpp`.
  Classify each as semantics, target encoding, physical resource, analytical
  work or unsupported restriction. Remove the last category.
- In `tests/ut/cpp/backend_extension_test.cpp` verify independent target
  construction, supported and unsupported endpoints, unseen legal descriptors
  and valid/invalid windows. Characterize current evidence-dependent ownership
  (`vec_to_mat_cost.cpp:176–179,359`). S1 records this dependency. Remove it
  atomically per migrated group in S3–S4. Require identical legal choices,
  storage and forced output with all calibration removed for each migrated
  group and globally by S5. Vary one physical fact at a time.

### S2 · Simplify ordinary prices (after S1)

- Refactor `operation_prices.h:81–130` and `operation_prices.cpp:211–405`.
  Replace the formula and index handoff between extraction and evaluation
  with direct calls to the small analytical helpers on finalized configs.
  Preserve loads, stores, row expansion, transpose, aliases and MX Right.
  Leave unmigrated handoffs isolated. Use the sequence below.
- Compare every ordinary candidate, effective conversion, storage claim and
  emitted operation against S0 in default mode. Test invariant price shifts,
  distinct transpose costs and a shared copy paid once. Explain any drift
  before continuing. No change to 910 choices is expected.
  Extend `test_private_transpose_price_uses_consumer_lifetime` and the
  `local_vec_load_layout` regression. A blocked shared copy must still allow
  a locally validated transpose with normal price and private scratch.
  Preserve the 512-cycle adapter in both operation orders.

**Finalization order.** Today `extractor.cpp:5911–6050` evaluates prices,
sanitizes layouts using the previous minimum, clones shared producers, then
freezes prices. S2 preserves this fallback for characterization. For each
group migrated in S3–S4 use the following order.

1. Resolve mutation, split and domain constraints. Retain the original
   lowering and its own facts for a declared-layout fallback. Sanitize
   candidates by legality independently of their price.
2. Group surviving readers by value in one indexed traversal. Intersect
   compatible pitches, add proven NZ outputs to the producer and admissible
   domain, then remove unmatched direct reader variants. Recheck source
   constraints and retain a legal fallback for every affected operation.
   Keep grouping linear in uses for a fixed set of pitches. No combinations
   of all reader choices or repeated full IR scans. Test a direct-only NZ
   output in the admissible domain when Flat → NZ conversion is forbidden.
3. Price every surviving implementation after creation, including new NZ
   producers and fallback configs. Never inherit a discarded minimum or
   the flat clone's price. Disable the old ranking, proxy, comparative
   overrides and preferred pitch for this group in the same change.
4. Freeze and validate the instance once. Test a sanitized fallback with
   a cheaper discarded peer, a direct clone with unequal store price and
   a missing reader pitch. Retire the legacy minimum fallback for ordinary
   operators by S5, reviewing any change against the S0 baseline.

### S3 · Express native single-reader FIFO as factors (after S2)

- Start with unsplit `tile.col_expand_mul`. Use the same proof for all
  supported dtypes and dimensions. Extend to column add and cast with their
  actual numerical checks. In `extractor.cpp:4097–4168,5958–6038` emit
  producer outputs and transfer demands as above. Replace combined route
  prices in `vec_to_mat_cost.cpp:146–367` with component estimates.
- Update `writer.cpp:475–524,1847–1901,2390–2504` to read the selected
  producer and materialize exactly one matching implementation. In particular
  replace the `shared_readers != 0` distinction at line 505 and the flat-only
  single-reader expectation in `RewriteDirectTileProducer` at lines 3045–3052.
  Bind each direct producer once and assert its selected NZ output matches
  the destination pitch and every reader. Share
  register plan facts with `nz_register_producer.cpp`. Check native plus
  one TMOV, direct with no TMOV, both pitches and fixed transfer count.
  Verify public DSL → AutoLayout → mixed lowering → emitted helper.
- In S3 and S4 migrate probe reporting and forcing with the group
  (`auto_layout_solver.cpp:442–459,995–1003`). List the producer configuration,
  copy ownership, transfer charge and complete assignment cost separately.
  Price overrides must name the affected component and apply once. Reject
  ambiguous legacy overrides. For each complete alternative constrain the
  route, re-solve and check writer agreement. A local mismatch against frozen
  peers in `CompareHandoffWithPeers` (lines 570–588) cannot prove global
  infeasibility. Force a single reader with its peer free, then
  reject incompatible forced direct pitches for the same value.

### S4 · Share representations and preserve protocols (after S3)

- Generalize the same encoding to complete reader groups and explicit
  inserts. Then migrate split FIFO, split gather and outlined VF cases
  individually through the representability gate. Update `model.cpp:804–918`
  and writer conversion placement together. Never use evidence to decide
  whether a copy can be shared.
- Test two and four readers, different pitch demands, aliasing, extra flat
  use, mutating reads, nested loops, dynamic trip counts, partial windows,
  mismatched multiplicity and pipe capacity. Include skewed lifetime and
  exact-fit vs one-byte-short capacity tests for each materialization.
  Compare against `tests/ut/ir/transforms/test_expand_mixed_kernel_a5.py`.
  Verify emitted pitches, slot order, masks, copies, synchronization and UB.

### S5 · Retire special selection and redundant pricing machinery (after S4)

- Delete production calls to `VecToMatDeviceRanking`, the 64×144 preference,
  the 48-epoch contrast, ordinary profile voting and candidate rotations.
  Remove price-driven ownership and the shared repack proxy. Keep fields
  read by the frozen solver neutral. Preserve physical capability checks.
- Remove the optional registry dependency from AutoLayout decisions once
  S0 consumers are migrated. Audit `include/pypto/backend/common/operation_cost.h`,
  `src/backend/common/operation_cost.cpp`, `src/backend/ascend/pto_operation_cost.*`
  and registration in `src/backend/ascend/910/backend_910.cpp:51` and
  `src/backend/ascend/950/backend_950.cpp:56`, plus `CMakeLists.txt:483–484`. Retain independent users and public
  compatibility. Move experimental profile comparison to the probe or offline
  tooling. Document deprecated experimental switches and replacements.
  Preserve list, force, cost breakdown and emitted-IR replay workflows.
- Delete obsolete production code after migration. Verify that enabling
  diagnostics cannot alter choices. Keep all correctness and resource tests.

### S6 · Validate generalization and calibrate coefficients (after S5)

- Replay the 64 baseline inputs and fresh independent programs. Hold out
  complete shape families, producer types, unrelated application kernels
  and consumer schedules before fitting. Exercise adjacent widths, tails,
  different supported dtypes, new fanouts, static 47/48/49 and 63/64/65,
  symbolic bounds and new GM reuse. These are tests only.
- Validate forced alternatives first. Require matching numerical results,
  packed bytes, guards, protocol and selected versus emitted implementation.
  Compare the unforced compiler, previous compiler and fastest validated
  forced alternative on the same inputs. Record selected/fastest time,
  paired 95% interval, noise controls, UB, feasibility and compile time.
  Recheck A5 Qwen `wy_fast` and `chunk_o` and the 910 authored layout and
  speedup cases. Identify unavailable hardware coverage explicitly.
- Freeze tolerances and predictions before timing. Investigate resolved
  regressions against the original and any new feasibility loss. Block rollout
  until explained and accepted. Keep uncertain cells unresolved. Update both
  languages of the linked operation-cost and calibration docs with results.

## Running the gates

From the current worktree, use its own built extension and runtime.

```bash
source .claude/skills/testing/load-env.sh
cmake --build build --parallel "$PYPTO_BUILD_JOBS" --target auto_layout_solver \
  pypto_core pypto_auto_layout_pass_test pypto_auto_layout_solver_test pypto_backend_extension_test
ctest --test-dir build --parallel "$PYPTO_TEST_JOBS" -R 'auto_layout|backend_extension' --output-on-failure
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python -m pytest -n "$PYPTO_TEST_JOBS" -q tests/ut/ir/transforms/test_auto_layout*.py \
  tests/ut/ir/transforms/test_expand_mixed_kernel_a5.py
probe=build/tests/ut/cpp/auto_layout_solver
"$probe" "$input" --backend a5 --dump-parity
"$probe" "$input910" --backend a2a3 --dump-parity
"$probe" list-vec-to-mat "$input"
"$probe" force-vec-to-mat-sites "$input" "$output" "$op_id=$route"
git diff --exit-code 5ce31d8c -- src/ir/transforms/auto_layout/solver.cpp include/pypto/ir/transforms/auto_layout/solver.h
```

Set `input` and `input910` to captured pre-pass programs for 950 and 910,
`output` to a fresh path, and select `op_id` and `route` from the A5 list. Keep hardware work separate from build
and compiler checks. Submit **every** device run through TaskQueue.

```bash
task-submit --list
task-submit --device auto --max-time 3600 --timeout 0 --run 'bash "$benchmark_driver"'
```

Export `benchmark_driver` to point to the prepared validation driver. Use
the granted logical device via `TASK_DEVICE`. Never change
`ASCEND_RT_VISIBLE_DEVICES`, nest submissions or wrap locks. Split long jobs
into at most one hour each. For 950PR use Ascend950 ONBOARD with the PYPTO
memory planner. Record compiler, extension, runtime, PTO-ISA, PTOAS, SDK,
firmware and granted board for each study. No direct card access.
