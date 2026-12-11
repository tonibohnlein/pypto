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
