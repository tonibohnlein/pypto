# AutoLayout operation costs

AutoLayout uses analytical operator and conversion prices. A2/A3 and A5
supply separate capabilities and rates. The [pricing architecture](#operator-pricing-architecture)
describes the shared objective. For a concrete decision, inspect the
selected configuration and its materializations with the probe below.

Core prices apply per invocation. Local adapters stay on the configuration
that uses them. A shared adapter is charged once per materialization, with
the invocation and reuse policy at its value. Explicit conversion overrides
retain precedence for materializable conversions. A source or profile miss
preserves the analytical price and the legal configuration.

## Vec-to-Mat capabilities and price coverage

The backend declares plain NZ, row-plus-one NZ and flat transfer support for each endpoint. Explicit AIV insert and unsplit FIFO use separate checks. Split FIFO validates both lane windows. Split gather provides the automatic IR adaptation and checks its permitted pitches against the split FIFO that emits the transfer. Register producer discovery checks the producer's supported dtype, address mapping and use pattern independently of prices. The same logical candidate must also pass the endpoint check. These native routes continue to cover FP16 and BF16. MX FP8 staging has its own capability.

A whole-byte native panel has `32 / dtype.GetByte()` columns. Short single-panel ND inserts can remain legal when they cannot form an NZ box. Extraction checks box geometry before constructing an NZ tile and records the separately accepted repack pitches. Storage validation also checks the target and known geometry.

Explicit inserts retain the actual operand slot. The solver can share
a pack between compatible readers or place it privately when necessary.
Split gathers preserve their lane windows, slot order, local copies and
joined storage. An outlined VF without an independent graph producer owns
its changed stores locally. Check `local_store_cycles` for this case.
When the transport permits a one-panel flat input, its descriptor covers
the same payload. Forced source constraints distinguish a direct NZ writer
from a flat producer plus a copy even when the reader consumes identical NZ.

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

These profiles provide diagnostic comparisons. A whole-program measurement
can test a prediction but cannot identify which instruction caused a delta.
Keep the analytical cost, legal implementations and storage requirements
independent of the presence or absence of a matching profile.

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
  --write-priced-ir after.msgpack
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

Use `--shadow-operation-costs` with the parity probe to collect profile
diagnostics. The former `--apply-comparable-operation-costs` is deprecated.
It now requests shadow collection only. Check that both modes preserve
default prices, the solver objective and writeback. For an intervention,
use an explicit component override in the offline probe. Use
`--vec-capacity-bytes` to lower the region limits for a capacity test.

### Explain an A5 handoff decision

```bash
build/tests/ut/cpp/auto_layout_solver explain-vec-to-mat before.msgpack \
  --write-priced-ir after.msgpack
```

Use `list-vec-to-mat` to obtain the reader ID and legal alternatives.
`explain-vec-to-mat` also reports rejected candidates. For each modeled
handoff it constrains one choice and solves again, letting the other readers
adapt. Read `producer_config`, `producer_cycles`, `copy_ownership`,
`copy_cycles`, `transfer_cycles` and `local_store_cycles` together. They
describe individual components. Use `assignment_cycles` for the objective
of the complete assignment. Summing site rows would double count shared work.

```bash
probe=build/tests/ut/cpp/auto_layout_solver
"$probe" list-vec-to-mat before.msgpack
"$probe" force-vec-to-mat-sites before.msgpack forced.msgpack "$reader=register-row-plus-one"
"$probe" price-vec-to-mat-sites before.msgpack priced.msgpack "$reader=pack:plain=40"
```

Replace `reader` with an ID from the list. A plain or padded pack can be
shared or private. Use `plain-private` or `row-plus-one-private` to require
private placement. Request a producer, pack or transfer override with
`COMPONENT:LAYOUT=CYCLES`. The layout is `flat`, `plain` or `row-plus-one`
as applicable. A producer or shared pack has one owner. Conflicting
prices for the same component and conflicting direct pitches are invalid.
Constrain the modeled capacity with `--vec-capacity-bytes`.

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

AutoLayout minimizes the sum of selected operator costs and materialized
conversion costs. Extraction builds ordinary `OperatorConfig` alternatives.
The same treewidth DP selects compatible configurations on both targets.
[The migration plan](auto-layout-cost-simplification.md) records the invariants
and the checks against the previous compiler.

### What belongs in a price?

| Work | How to price it | Owner |
| --- | --- | --- |
| Add with identical execution | Element count divided by vector throughput | Operator |
| Matmul with a fixed schedule | Target MAD overhead and dtype-dependent block counts | Operator |
| Operand move or store | Actual traffic, addressing and applicable issue or drain terms | Move or store |
| Metadata view | Zero copy cost if the view is valid | View |
| Physical transpose or repack | Startup and read/write work for the materialized tile | Value for a shared result, consuming configuration for a private result |
| Fused producer | Its emitted arithmetic, conversion and stores | Producer implementation |

An invariant term cancels when its *effective* cost is equal across alternatives.
Retain it for diagnostics. Keep included issue cycles distinct so the existing
reuse and invocation rules still apply. The solver sees finite prices fixed
after the legal layouts and their implementations are known. A profile miss
cannot remove a configuration.

`LayoutCostModel::SetBackend` binds the target layout, L0 and memory facts.
Ascend910 (A2/A3) uses its own transfer and addressing rules including Gap16.
Ascend950 (A5) uses byte pitches, target-specific strided transfers and the
A5 register writer capabilities. The same formulas use the target's rates.
A supported layout still needs a valid physical window and a legal lowering.

### A5 handoffs

Each handoff candidate records a demand `D` for its actual operand slot. The
producer's output `S` satisfies that demand directly or through one legal
shared conversion. An optional requirement `R` constrains `S` even when a
conversion exists. A private adapter can convert `D` to the execution layout
at the reader. For example, a column-major load can feed a shared transpose to
flat row-major, followed by a private NZ pack.

A direct producer rewrite carries an explicit plain or RowPlusOne NZ pitch.
`PhysicalHandoffLayout()` returns that pitch for a rewrite and the execution
input layout for other uses. A padded direct allocation also records its
definition event for Vec capacity. Authored NZ can transfer with its original
producer.

| Handoff | Layout contract | Cost ownership |
| --- | --- | --- |
| Shared pack | `R` is flat and `D` is NZ | One conversion per value and target pitch, at the materialization's invocation count |
| Private pack | `D` is flat and the adapter supplies NZ | One pack per reading invocation |
| Modeled producer writes NZ | `S = R = D` at the selected pitch | One full NZ implementation per producer invocation |
| Outlined VF writes NZ | The graph source and demand stay flat while the actual write supplies NZ | The handoff price includes the VF stores at the actual written pitch |

Each reader pays its transfer, including any modeled move after the transfer.
An outlined VF supplying a private pack pays for its flat stores and the
reader's pack separately. A backend fallback includes any embedded pack and
its scratch in the implementation's cost and capacity accounting.

For a producer with two compatible readers the following are possible totals,
in illustrative cycles per invocation.

| Produced value | Producer | TMOV | Transfers | Sum |
| --- | ---: | ---: | ---: | ---: |
| Flat with one shared NZ copy | 32 | 48 | 2 × 32 | 144 |
| Flat with two private NZ copies | 32 | 96 | 2 × 32 | 192 |
| Direct NZ | 50 | 0 | 2 × 32 | 114 |

Raising just the direct implementation to 90 makes the shared copy cheaper.
At 80 either optimum is valid. Generalize the accounting by charging one
copy per distinct materialization and one transfer per reader. Count a
RowPlusOne allocation's extra 32 bytes per panel over its real lifetime.
The extra row changes addresses and capacity. No additional logical elements
are transferred.

Separate these questions when extending a lowering.

1. Can this producer write the representation and can every affected use
   consume it? Check numerical modes, indexing, valid windows, mutation,
   allocation and synchronization. A direct writer must agree with its
   readers on the pitch. A flat reader may require the native result.
2. Can a copy dominate all uses without crossing a write or changing its
   execution domain? A local copy belongs to the consuming configuration.
   A shared conversion must be feasible across the whole live interval.
3. What changes in the emitted work? Use physical quantities such as active
   lanes, chunks, panel stride, issued transfers and bytes. Preserve actual
   invocation counts. Timing evidence adjusts estimates only. No case name,
   exact benchmark shape or trip count should decide a tie.

See [the A5 measurements](a5-vec-to-mat-calibration.md) for the difference
between isolated costs and complete program timings.

### Following an implementation through the compiler

1. Start with the target in `ascend_layout_spec.h`. Check the endpoint
   separately from the producer. `nz_register_producer.cpp` derives the
   register lane count from **input** element width, and the panel width
   from **output** element width. A direct cast must preserve rounding
   and saturation. A packed MX payload has a different representation.
2. `extractor.cpp` constructs each implementation with its own core
   estimate. The helpers on `LayoutCostModel` return cycles and, for loads,
   included issue cycles. A temporary record retains the declared cost at
   the same extraction site in case no alternate configuration survives.
   Finalization resolves layout domains and discards unsupported candidates
   before creating the compatible native producer outputs.
   The flat column add or multiply uses the same estimate whether or
   not a reader permits direct NZ. A5 charges the dense row loop by rows
   and register chunks. A2/A3 retains the vector throughput estimate.
3. Extraction composes candidates from accepted operand layouts, legal
   copy placements and proven writer implementations. Native writer demands
   stay flat during sanitation. Finalization intersects the pitches supported
   by the producer and every reader in its group before setting `D = R = S`.
   For a single-panel transfer reading a transpose directly, mixed-kernel
   expansion checks that the full initialized window survives through the
   view and TTRANS before emitting the push.
4. `operation_prices.cpp` adds private adapter work after finalization and
   then freezes prices. `model.cpp` prices the value's shared conversions.
   Diagnostics use the same physical pitch as writeback and leave prices
   and selection unchanged.
5. The existing solver selects the assignment and checks Vec pressure.
   `writer.cpp` materializes a direct producer once or creates the required
   copies. Inspect the caller and its VF helper to verify the pitch and count
   actual transfers. An equivalent serialization alone cannot verify device
   code.

For example, the FP16 64×144 two-reader fixture admits a padded direct
writer at a capacity of 37,440 bytes. At 37,439 it chooses a single later
padded copy. This copy fits at 37,152 bytes, the sum of the 18,432-byte
flat tile and 18,720-byte NZ tile. At 37,151 bytes the solver selects a
plain direct writer. This difference comes from lifetimes. The three
transitions are checks on a particular input and its modeled allocations.

## Validation against `5ce31d8c`

The acceptance corpus contains 62 Ascend950 captures and two Ascend910
captures. On all 64, default and both diagnostic modes produced identical
full-precision parity records and serialized writeback where feasible.
DP and automatic selection retained 63 feasible optima and the same
blocked indexer with an oversized pipe. The greedy FM stop reason changed
on one input with identical writeback. The solver implementation and header
are unchanged.

Relative to the old compiler, 23 of the 63 serialized programs changed.
Fourteen switched to direct writers and five changed pitch. Two differed
in statement order and two printed identically. The modeled Vec peak rose
by 128–512 bytes on 15 inputs and was unchanged elsewhere. No measured
profile is needed to extract any of these alternatives. The last adjustment
for masked gathers changed just six component costs on three short-row
programs. The probe verified 74 selected IR rewrites and 247 alternatives.
It also reported 25 selected backend or baseline paths and four blocked
sites. These counts include overlapping captures.

The one-run median extraction plus automatic solve time went from 2.04
to 2.48 ms. Sums were 373.63 and 374.59 ms. These are separate runs
under different host load. They are a coarse compile-time check.

Off-card controls included FP16 and BF16 add and multiply, three GM input
buffers, symbolic bounds and fixed bounds 15, 16, 47–49 and 63–65.
All 168 single-reader cases retained the four pitch and writer alternatives.
Sixteen more cases exercised two through five consumers. The Qwen
`wy_fast`, `chunk_o`, explicit-insert and A2/A3 transpose anchors matched
their prior PTO and generated C++ where present. Fifteen weight and loop
controls on the two targets reproduced their prior post-pass IR and PTO.
The Ascend910 checks are compile-only. No 910 timing was collected.

### A5 PyPTO-Lib coverage after simplification

The 2026-12-15 sweep compared `1767fd9` with its Default strategy on
PyPTO-Lib `77d40ed`. Of 26 primary cases, 12 ran faster, 11 emitted identical
in-core binaries and orchestration C++, and three remained unresolved.
The same classification held for device wall time. These are separate
single-device measurements. The GDN layer and block already include the
individual stages.

| Workload | Effective time saved vs Default (paired 95% interval) |
| --- | --- |
| Qwen GDN `wy_fast`, 1,024 tokens | 49.49% [48.94, 50.05] |
| Qwen GDN `chunk_o` | 5.69% [5.24, 6.14] |
| GDN layer / block | 7.25% [7.02, 7.47] / 4.15% [3.91, 4.38] |
| DeepSeek pooled FP8 scorer, four queries, N128 | 40.76% [40.69, 40.82] |
| Same scorer, one query, N128 | 51.05% [50.90, 51.21] |
| Four queries, N32 / N64 / N96 | 34.24% [34.20, 34.28] / 58.89% [58.87, 58.92] / 43.67% [43.54, 43.80] |
| GLM KDA Q projection | 10.13% [9.49, 10.78] |
| DeepSeek ViT up / down projections | 6.94% [6.46, 7.42] / 3.39% [3.27, 3.51] |

All five scorers reproduced the earlier winning binaries. The N128 result
reproduces the historical 40.77% saving within uncertainty. The earlier
four-query comparison used a reordered baseline. Only N128 is a library
call width. Each scorer processes 1,024 query tokens and 1,024 keys.

The 21 previous-layout comparisons replayed `5ce31d8` post-pass IR through
the same downstream compiler. Eighteen inputs matched byte for byte and
three matched structurally and in printed IR. Eighteen outputs had identical
code. Only `solve_tril` changed, including inside the layer and block.
The first two of three pushes switched from standard to padded NZ.
At 4,096 tokens it took 0.63% longer [0.54, 0.72] than the prior layout,
below the 1% screen. The layer still saved 5.50% [5.38, 5.62] vs Default.
The other unresolved primary cases were `chunk_h` and MTP. The identical
MXFP8 `group` control omits an identity slice in both arms because the
original explicit-stride view failed compilation.

#### Check coverage offline

The [paired block medians](../../../../tests/benchmarks/a5_vec_to_mat/lib_coverage.csv)
cover the 26 cases and six extra runs. The latter check three forced route
comparisons, two longer inputs and the library ring heap. At equal padded
pitch, direct writes saved 27.24% in `wy_fast`, while repacking saved 7.53%
in `chunk_o`.

```bash
python tests/benchmarks/a5_vec_to_mat/lib_coverage.py
python tests/benchmarks/a5_vec_to_mat/lib_coverage.py --metric device_wall_us
```

Pass another CSV in the same format as a positional argument to check
for missing comparisons and previously resolved wins requiring review.
Within each run and case, align space-separated block medians by position.
`control` repeats the Default handle. `same_as_auto` records matching
in-core hashes and caller source. Use `plain` and `padded` for repacks,
`flatdirect` and `direct` for standard and padded direct writes.
Each arm passed the reference and bitwise peer checks. Each block rotated
arm positions across inputs, with 10 warmups and 12 timed dispatches
per arm. Effective time spans orchestration and scheduling on device.
Compute percentage savings within each block and a two-sided Student t
interval across blocks. Require the interval to clear both ±1% and the
symmetric band spanning the control interval. Intervals are per comparison.

Hardware runs used TaskQueue, Ascend950PR V100, ONBOARD, the PYPTO planner,
runtime `9302b03`, PTO-ISA `01439aa`, PTOAS 0.80 and CANN 9.3.0-beta.1.
Software 25.9.0 and firmware 9.2.0.103.201 reported compatibility NOK.
The local `build_output/lib-benchmark` archive holds device drivers, raw
traces and reproduction instructions. The offline check requires only Python.

## Previous implementation at `5ce31d8c`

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
for specific 64×144 FP16 writers. The old probe reported `padded-register`
separately from the analytical price. This preference has been retired. The unmatched MTP saturation-off
cast and multirow FP16 operation profiles still use their fallbacks.
