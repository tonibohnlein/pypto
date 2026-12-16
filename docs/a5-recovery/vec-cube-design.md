# Generic Vec → Cube layout choices on A5

Accepted by the compiler engineer for implementation · 2026-12-16 · static design review only. Builds, tests and replay remain future gates.

Work in `native-auto-layout-a5-calibration` at `bb1cb190c191c2feada55259ab710e82612f2f1a`. Paths below are relative to this worktree. Leave `native-auto-layout-a5` and its migration packages paused. This plan follows the completed work in [operation costs](../en/dev/codegen/auto-layout-operation-costs.md). All line numbers refer to this baseline.

## Decision and scope

Let the same operator and conversion model describe a mutable read, an ordinary shared pack and a producer that can write a new layout. Today those choices already participate in global optimization. The remaining coupling is in constructing configurations, recognizing which producer owns a write, and recovering the physical tile during emission. Replace the handoff route list with a small composition of legal input uses and explicit producer implementations. Keep hardware proofs and IR rewrites with the code that understands the target.

The success test is that adding another already-lowerable producer of an existing representation needs a capability, its price and its lowering, with **zero edits** to consumer selection, assignment, capacity accounting or route naming. A new layout or storage lifetime is a separate capability. Preserve the existing candidate set and order, analytical rates, tie breaks, diagnostics, feasibility, and generated code. Do not widen eligibility, recalibrate prices, change AutoTileL0 or fold FIXPIPE casts here.

Freeze `src/ir/transforms/auto_layout/solver.cpp` and `include/pypto/ir/transforms/auto_layout/solver.h` byte for byte. Preserve all solver-visible semantics, including methods called from the solver. Keep the treewidth DP, reconstruction and capacity repair intact. No second graph, new search, policy registry or per-kernel ranking.

**Card policy for every package.** All checkout, build, PyPTO specialization, lowering, device binary compilation, linking, fixture generation, validation setup, CPU tests, comparisons and reporting run off-card. Use a CPU shell or `task-submit --no-device`. No card is needed for this refactor by default. If a separate hardware check is warranted, prepare and verify the artifacts off-card first. Submit only the prebuilt device runner via TaskQueue and exit promptly after device work and result capture. Never hold a card between jobs, during JIT compilation, or while inspecting results. Split any launcher that compiles on first use before booking. Never assign visible devices manually or invoke an NPU program outside TaskQueue.

## The contract

`S` is the actual producer output in the optimization graph. `D` is the demanded layout, satisfied by S itself or one legal shared conversion S → D. `R` optionally requires S to equal a specific layout even when a conversion exists. `L` optionally converts D privately at the use. The execution operand is L if present, otherwise D. A separately bound producer rewrite may supply a different physical tile to the handoff. This last distinction matters for an outlined vector helper with no independently priced producer node.

Let F be flat row-major and P either accepted NZ pitch. The table describes **finalized** configurations. Each row is an example of composition, never an enum consumed by the optimizer.

| Use | R | D | L | Physical source at transfer | Owner beyond the transfer |
|---|---|---|---|---|---|
| Existing ordinary flat | unset | F | — | F | Any legal incoming conversion |
| Existing flat with coupled writer | F | F | — | F | Existing producer or outlined stores |
| Authored NZ | P | P | — | P | No producer rewrite |
| Shareable pack | F | P | — | P | One conversion per value and demanded layout |
| Private pack | unset or F when coupled | F | P | P | This reader |
| Native producer writes NZ | P | P | — | P | The selected producer configuration |
| Outlined helper writes NZ | F | F | — | P | Coupled stores in the handoff |

An ordinary column-major load can first transpose to F, then supply a private pack. Forcing R = F on every private use loses that option. Conversely, a shared pack requires a real F producer. A native direct use cannot be satisfied by a pack. An authored NZ tile and a rewritten producer can have identical physical layouts and require different emission. A direct outlined write changes real storage while its optimizer-facing source and demand stay flat. Retain this exception until a separate project can prove a real producer node, identity, invocations and lifetime for that helper.

For two readers invoked once, take artificial costs of 32 for flat production, 48 for a pack and 32 per transfer. A shared pack costs 144, two private packs cost 192 and direct production at 50 costs 114. Raising only direct production to 90 makes it cost 154 and the shared copy wins. The crossover is 80. Use this as a cost test with competing pitches and existing flat transfer disabled by the fixture. Test equality using the baseline tie break. No route gets a fixed preference.

## Packages in dependency order

In the package descriptions `src/` abbreviates `src/ir/transforms/auto_layout/` and `include/` abbreviates `include/pypto/ir/transforms/auto_layout/`. Snippets illustrate contracts, with error plumbing omitted. Stop on any unexplained difference. Review and accept one package before starting the next.

### G0 · Freeze the oracle off-card

Start from the recorded revision. Save `git status --short --branch`, submodule revisions, compiler and extension paths, build settings and a fresh run of the validation commands below. Use a unique ignored output directory for each run. Preserve the existing FIXPIPE handoff. Reuse the local input corpus and scripts, never another checkout's binaries.

Capture ordered configurations including source slot, demanded and required layouts, private conversions, actual physical pitch, producer identity, output, price, issue cycles, invocation counts, private bytes, allocation start and shared readers. Capture selected conversions, feasibility, peak UB, assignment after repair, diagnostics on and off, forced alternatives and the post-pass IR. For baseline-only comparisons normalize the old direct flag plus the padding start's **presence** to an explicit pitch. Never normalize away the start index itself. Cover a zero start. Include both extraction with writeback bindings and cost-only extraction without them.

Use `tests/benchmarks/auto_layout_solver.cpp` for the existing dumps and forced runs. If a field is absent from a dump, first add a test-only snapshot at the baseline without changing prices or selection. Preserve raw outputs separately. Record operator count, candidate count, `sizeof(OperatorConfig)` and repeated off-card extraction and solve times. This is the reference for G1–G4.

### G1 · Make the physical write explicit

Today `src/writer.cpp:489,520,2499`, `src/operation_prices.cpp:320` and `tests/benchmarks/auto_layout_solver.cpp:318,372,575` recover a pitch from a UB lifetime. For example, the writer chooses a tile using

```cpp
const auto& type = config.register_padding_begin ? plan.padded_type : plan.nz_type;
```

Replace the direct-write Boolean at `include/model.h:200` in place with one compact typed field. Keep the allocation event exclusively for capacity. Both optional types could distinguish absence from a plain pitch. Use a small explicit type to exclude `CompactMode::normal` and keep the state compact. Check the mapping from actual layouts to this tag in the extractor.

```cpp
enum class NzWritePitch : uint8_t { Plain, RowPlusOne };
std::optional<NzWritePitch> direct_nz_write = std::nullopt;

// OperatorConfig, valid only for a handoff with its source slot set
LayoutSpec PhysicalHandoffLayout() const {
  INTERNAL_CHECK(vec_to_mat_source && *vec_to_mat_source < input_layouts.size());
  if (!direct_nz_write) return ExecutionInputLayout(*vec_to_mat_source);
  if (*direct_nz_write == NzWritePitch::Plain) return LayoutSpec::FractalNZ();
  INTERNAL_CHECK(*direct_nz_write == NzWritePitch::RowPlusOne);
  return LayoutSpec::FractalNZRowPlusOne();
}
```

The tag describes only a producer rewrite. Keep `ExecutionInputLayout` and `RequiredSourceLayout` unchanged. In `src/model.cpp:270–282` include the tag in equality. Update `HasSharedVecToMatPack`, extraction, writer, diagnostics, probe and all aggregate constructors, including `tests/ut/cpp/auto_layout_{solver,pass}_test.cpp`, together. Use `.has_value()` for Boolean assignments and comparisons such as `tests/ut/cpp/auto_layout_pass_test.cpp:3437,4595`. Rebuild every dependent target. This C++ field change is source-visible. Check binding and stub references before landing. Preserve the external probe spelling and Python API.

```cpp
const auto physical = config.PhysicalHandoffLayout();
const bool padded = physical == LayoutSpec::FractalNZRowPlusOne();
const auto& type = padded ? plan.padded_type : plan.nz_type;
// Check EffectiveTileLayout(type) == physical before binding storage.
```

Use this inside the direct branch, including helper materialization. Validate pitch against the actual supported output type and backing. Reject a missing source slot, unknown pitch, private conversion on a direct slot, inconsistent direct pitch and allocation event, missing writer binding at emission, or incompatible readers. Padded direct requires a valid definition event, including index zero. Authored and converted padded tiles gain no direct event. Verify each selected native output matches the required source and demand after finalization. At writeback check the actual emitted operand independently. Keep the plan in `LayoutWritebackBindings::nz_register_producers` keyed by stable reader op ID. Use the existing plan identity for grouping, never a configuration pointer, index, note or price. Cost-only extraction must need no IR bindings.

**Gate** — Select plain and padded direct for native and outlined producers, compare helper stores and caller types to the selected pitch, and exercise malformed inputs. Changing only the event index must never change the derived pitch. Verify authored NZ emits no helper. Confirm the normalized G0 snapshots and all existing C++ tests agree.

### G2 · Reuse one input contract across operations

In `src/extractor.cpp:4053–4086` the same facts are written separately for each recipe. A mutable read at `:3024–3035` privately converts by editing two fields directly.

```cpp
// Current private mutable read
cfg.local_vec_conversions.emplace_back(i, required);
cfg.input_layouts[i] = input.current_layout;

// Current shared pack
shared.required_source_input = slot;
shared.required_source_layout = value.current_layout;
shared.input_layouts[slot] = route.pitch;
```

Introduce one construction-only helper in the extractor. Keep `OperatorConfig` as the only persistent representation. Apply the same helper to the mutable read and the handoff.

```cpp
struct InputUse {
  LayoutSpec demand;
  std::optional<LayoutSpec> required_source;
  std::optional<LayoutSpec> local_target;
};
void SetInputUse(OperatorConfig& cfg, size_t slot, const InputUse& use);

// Mutable read, preserving any existing source constraint
SetInputUse(cfg, i, {input.current_layout, ExistingRequirement(cfg, i), required});
// Shared pack and private pack on independent copies of the same transfer
SetInputUse(shared, slot, {pitch, flat, std::nullopt});
SetInputUse(local, slot, {flat, producer_constraint, pitch});
```

Resolve an existing implicit requirement against the original demand before editing it. Leave an unchanged implicit requirement implicit. Equality compares the raw optional field. If D must change and implicit R would change with it, explicitly retain the old R. Add a synthetic test for both forms. Keep the protected MX RHS transpose at `src/extractor.cpp:5231–5239` unchanged. Restrict the helper to supported configurations. A local target must be legal for the operand, distinct from the demand and unique for that slot. Preserve ordering across slots and validate indices. The current encoding supports only one hard-required source slot per configuration. Never overwrite another slot's constraint or silently discard it. Preserve other slots and load-output adapters. Keep placement and backing legality outside this mechanical setter.

Move the assignment of `vec_to_mat_source`, the direct tag and any padding event into a thin handoff-specific helper. Do not default to slot zero. It receives the proven source slot and producer capability. A candidate for a native write is **staged** with D = F and R = P. Preserve that state until group finalization in G3. The mutable example needs no handoff metadata.

**Gate** — Verify ordinary mutable reads, multiple private operands, nonzero insert slots, a shared transpose feeding a private pack and an incompatible second required slot. Compare against G0 with the original route discovery still active.

### G3 · Compose capabilities, accepted operands and placements

Replace `HandoffRecipe`, `HandoffRoute`, `LegalHandoffRoutes` and the recipe switch in `src/extractor.cpp:3916–4095` incrementally. Keep the existing backend in `src/backend/ascend/ascend_layout_spec.cpp` (full repository path) and `QueryProducerCapabilities` in `src/nz_register_producer.cpp:1419` authoritative. An endpoint accepts a **concrete tile** under its protocol. A producer offers only proven output implementations. A conversion describes supported storage and a legal insertion point. Keep existing backend tests for A2/A3 and A5.

```cpp
// Current structure
const auto candidates = LegalHandoffRoutes(handoff, value, cap, boundary, incumbent, partial_window);
for (const auto& route : candidates) {
  // Dispatch on Existing, Repack or Register, then expand placements.
}

// Proposed structure, schematic. Each emit call builds an ordinary config.
if (accepts_existing && allowed_existing)
  emit({current, producer_constraint, {}}, /*writer=*/nullptr);
for (const auto& pitch : proven_conversion_targets) {
  // Record accepted pitches before applying a diagnostic force filter.
  value.vec_to_mat_repack_pitches.Add(pitch.compact);
  if (!allowed_pack(pitch) || !has_storage(pitch)) continue;
  if (can_share && supports_shared(pitch))
    emit({pitch, flat, {}}, nullptr);
  emit({flat, producer_constraint, pitch}, nullptr);
}
for (const auto& impl : proven_writer_implementations) {
  if (!allowed_write(impl) || !accepts(*impl.output_type)) continue;
  const auto required = native_writer ? impl.output_layout : flat;
  emit({flat, required, {}}, &impl);  // Native demand finalized after sanitation.
}
```

Derive ownership on the producer side using both `NativeTileRecipe` and the existence of a graph producer at `src/extractor.cpp:4035–4040`. Return that fact with capabilities after site checks. The consumer never inspects the producer opcode or visits its recipe. Set `producer_constraint` to `value.current_layout` if a capability survived or the tile is already NZ, otherwise leave it unset. Feed those facts to `emit`, which copies them immediately. It never stores a pointer to a loop element. Grouping, cost ownership and physical selection are independent of emission order. Preserve the current order for stable ties. No product of every producer choice with every reader. Keep existing force labels, rejection reasons and diagnostic coverage. A force selects from proven alternatives and fails when unavailable.

1. Preserve existing flat window and authored NZ transfer proofs separately. Retain explicit insert, unsplit FIFO, split FIFO and split gather contracts, joined slots, valid shape, strides, offsets and alias proofs. Keep `has_dense_vec_span` for the proved split lane and `has_full_fifo_repack_span` at `src/extractor.cpp:4124–4130` for full FIFO sources. Partial packs permit only the proven plain pitch. Do not derive legality from price or add dtype, shape or model-name allowlists. Existing ISA geometry and lowering constraints must be justified by the corresponding instruction or storage proof.
2. A value's pitch set is the union of accepted **conversion** targets. It never authorizes another endpoint to read that pitch. Preserve `src/model.cpp:710–740`. A supported direct write does not imply a repack exists, or vice versa. Never invent an NZ → flat conversion. Preserve private use when shared placement fails. A shared pack needs the same execution domain, stable backing and validity, and no coupled opaque writer.
3. Preserve manual flags, pending pipelines, reader counts, same-domain and allocation checks. Revalidate late alias discoveries in `src/extractor.cpp:2989–3006,5640–5649`. Drop a stale shared candidate without losing its private alternative. Preserve both fallback paths. The earlier path at `:3043–3060` records `implicit_vec_scratch_`. The later one at `:5862–5893` sets `fallback.private_vec_bytes`. Never charge the same adapter through both. Early normalization of native D to P would incorrectly demand a repack proof during sanitation.
4. At `:5895–5970` retain the group proof in `FinalizeNativeFifoWriters`. Require the matching original flat producer, complete reader group, stable backing, equal invocation counts and an implementation for every reader of the pitch. Intersect pitches. Append each supported producer configuration and output layout once, prune unsupported direct uses, then set D = R = P for surviving native uses only. Keep the outlined helper's graph flat. A forced impossible group must fail. Verify the selected pitch across all readers during emission.

**Gate** — Run one-reader and fanout positive and negative cases. Include conflicting pitches, partial readers, a late mutation, mismatch in invocations, a short flat-only panel, an unsupported partial padded request and an implementation that supports only one direct pitch while both packs remain legal. Reprice to reverse the winner with an unchanged feasible graph. Demonstrate that a second existing native producer uses the identical composition code without dispatch on its opcode. Compare G0.

### G4 · Verify cost ownership and finish the migration

Preserve the order at `src/extractor.cpp:5971–5980`. Sanitize, finalize native producers, price private adapters, then freeze. Today `:4035–4054` computes an outlined store pitch through a route test. Instead compute it from the producer's **write**. A private pack reads flat stores, even if the handoff sees NZ.

```cpp
// Before
direct ? route.pitch : value.current_layout
// After, for a coupled writer only
const auto written = cfg.direct_nz_write ? cfg.PhysicalHandoffLayout() : value.current_layout;
cfg.op_cost_cycles = transfer + EstimateOutlinedVecToMatStores(model_, *cap->plan, value, written);
```

Make the distinction as soon as G3 removes the route switch. G4 audits and tests it. Determine ownership once from the existing plan and producer node. No additional cost registry. Keep the formulas in `src/nz_register_producer.cpp:1276,1306` and `src/vec_to_mat_cost.cpp:25–47`.

| Work | Charge and storage invariant |
|---|---|
| Native direct | Replace the flat producer price with the whole NZ implementation once per producer invocation. No extra store charge at readers. |
| Outlined writer | Preserve the coupled store term for flat and rewritten outputs where there is no independent producer price. No synthetic producer. |
| Shared conversion | One materialization per value and target at its actual execution frequency. Preserve each transfer and the shared lifetime. |
| Private conversion | `src/operation_prices.cpp:234–258` adds the validated local work once per use. Keep local load-output work separate. |
| Transfer and fallback | Each reader pays its transfer. Preserve split geometry, post-move, fallback pack and private scratch under `src/operation_prices.cpp:202–222`. Never add another demand for embedded fallback work. |
| Diagnostics | `src/operation_prices.cpp:315–343` reports the same physical layout as writeback. Store breakdowns are explanatory. Toggling collection cannot affect prices or choices. |

Retain finite nonnegative prices and `0 ≤ issue_cycles ≤ op_cost_cycles`. Preserve repeated-cost semantics. Keep `preferred_shared_repack` unset. Delete obsolete discovery code and duplicated pitch inference. Document the final contract in `docs/en/dev/codegen/auto-layout-operation-costs.md` and its `docs/zh/dev/codegen/` counterpart when implemented.

**Gate** — Require G0 parity, complete the regression matrix below, and have the compiler engineer inspect both generated callers and helper bodies. If a real compiler defect emerges, isolate it with a reproducer and a separate decision. Do not silently update the reference.

## Regression matrix and exit criteria

| Concern | Existing coverage to extend | Required observation |
|---|---|---|
| Cost and legality | `tests/ut/cpp/auto_layout_pass_test.cpp`, `TestFactoredVecToMatCosts`, `TestFixedHandoffGraphUnderRepricing` | Same candidates as prices change. Charge shared work once, local work per user, transfer per reader. Match an independently calculated objective and the baseline winner. |
| Bindings and fanout | Same file, `TestSharedNativeProducer`, `TestSingleDirectLayoutKeepsBothRepacks`, `TestNzRegisterProducerScoring` | No partial group rewrites. One writer per backing. Reordering config copies keeps the binding. Single-pitch direct never hides another lawful pack. |
| Pressure | Same file, `TestPhysicalFifoCopies`, `TestVecCopyLifetime`. Also `tests/ut/cpp/auto_layout_solver_test.cpp`, `TestVecToMatFanoutAndPhysicalFootprint` | Probe one byte either side of transitions. Confirm peak bytes, repaired assignment, reader consistency and blocked outcomes. |
| Lowering | `tests/ut/ir/transforms/test_auto_layout_vector.py`, `test_auto_layout_storage.py`, `test_expand_mixed_kernel_a5.py`, `tests/ut/codegen/test_reg_extended_codegen.py` | Check emitted allocation type, pitch of actual helper stores, number and placement of conversions and inserts, unchanged destination and mixed protocol. Use an independent inspection of IR or generated code in addition to the probe. |
| Diagnostics and forcing | `tests/benchmarks/auto_layout_solver.cpp` | Match selected and forced legal alternatives, rejection reasons for unavailable pitches, diagnostic on/off prices, reconstructed flat and NZ source layouts and results without bindings. |

For the existing FP16 64×144 two-reader fixture, expect padded direct at 37,440 bytes, a later shared padded copy at 37,439 and 37,152, and plain direct at 37,151. Flat takes 18,432 bytes and padded NZ takes 18,720. This tests a 288-byte difference charged from the right event. These numbers belong only in tests.

Protect these remaining solver dependencies. In `src/solver.cpp:2529–2537,2584–2589` conversion-only demands must stay distinct from producible layouts and the hard-required source must survive indexing. At `:680–690` only a real shared pack shortens the original lifetime. At `:823–887` account for local destinations plus maximum scratch and coalesce shared copies by value and target. At `:917–941` count the direct padding delta once per group from allocation through effective last use. Exercise the existing conflict repair with a tightly constrained group.

### Reproducible off-card checks on this machine

Run from the calibration checkout in Bash using the worktree's own build and Python extension. These commands are for implementation. The paths below `build_output/` are local and ignored. If reference inputs or scripts are missing, restore them or recapture the baseline before comparing. No hardware job is part of these checks.

```bash
set -eo pipefail
source build_output/phase2-producer/tests/benchmarks/env.sh
base=bb1cb190c191c2feada55259ab710e82612f2f1a
git diff --exit-code "$base" -- src/ir/transforms/auto_layout/solver.cpp \
  include/pypto/ir/transforms/auto_layout/solver.h
git diff --check
cmake --build build --parallel "$PYPTO_BUILD_JOBS" --target auto_layout_solver pypto_core \
  pypto_auto_layout_solver_test pypto_auto_layout_pass_test pypto_backend_extension_test
ctest --test-dir build --parallel "$PYPTO_TEST_JOBS" -R 'auto_layout|backend_extension' --output-on-failure
python -m pytest -n "$PYPTO_TEST_JOBS" -q tests/ut/ir/transforms/test_auto_layout*.py \
  tests/ut/ir/transforms/test_expand_mixed_kernel_a5.py tests/ut/codegen/test_reg_extended_codegen.py

gate="$PWD/build_output/simple-layout"
scripts="$gate/tests/benchmarks"
out=$(mktemp -d "$gate/generic-XXXXXXXX")
bash "$scripts/replay.sh" "$(basename "$out")"
bash "$scripts/sweep.sh" > "$out/sweep.txt"
bash "$scripts/many.sh" > "$out/many.txt"
printf 'Save this directory for comparisons %s\n' "$out"
```

Save the G0 directory as `reference`. Compare each subsequent `out` with that directory. The replay script's printed comparison against historical `s0` predates the current calibration and is informational.

```bash
diff -u <(cut -f1-6 "$reference/summary.tsv") <(cut -f1-6 "$out/summary.tsv")
diff -u "$reference/sweep.txt" "$out/sweep.txt"
diff -u "$reference/many.txt" "$out/many.txt"
```

Require the same 62 A5 and two A2/A3 captures, 63 feasible DP and automatic optima with matching post-pass IR, and the same blocked pipe at index 24. Compare full parity dumps as well as counts. All 168 single-reader and 16 fanout sweep results must match. Run the G0 supplemental snapshots, capacity boundaries, force checks and emitted-code inspection separately. Investigate any material growth in extraction time, memory per configuration or solve time under the same build settings. Do not treat run-to-run elapsed-time jitter as a ranking change.

If independent hardware confirmation is requested later, compare the precompiled unforced and forced artifacts on fresh inputs. Use the PYPTO planner, Ascend950 ONBOARD and one queue-assigned card per measurement job. Only an already built runner that performs device work belongs in the following template. Supply its path and prepared input manifest before submission.

```bash
task-submit --device auto --max-time 300 --timeout 0 \
  --run '"$DEVICE_RUNNER" --device "$TASK_DEVICE" --manifest "$PREPARED_MANIFEST"'
```

This illustrates the queue boundary for an executable with those flags. Export the two paths or substitute real paths and adapt flags to the runner. No nested submission, visibility override, build, JIT, idle reservation or postprocessing in the job. Save raw device results, exit the job, then verify correctness and analyze paired timing off-card. The client may wait in the queue without holding a device.

## What remains specialized

The shared input contract is generic across supported operations. Hardware acceptance, concrete NZ writes and backed storage proofs belong to the target and lowering. The solver still has historical fields for demand-only layouts, reader grouping, lifetime shortening and padding. The compatibility layer preserves them. Removing those fields would require separate authorization to change solver indexing and capacity accounting. Consider a generic distinction between produced and convertible layouts plus allocation deltas with an owner and live interval only when a second use justifies it. The treewidth recurrence is independent of that future decision.

Before resuming the clean port, review evidence from G0–G4 and decide which finalized files to migrate. The calibration worktree remains the sole implementation target for these packages.
