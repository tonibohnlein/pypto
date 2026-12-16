# A5 FIXPIPE quantization recovery handoff

Checkpoint on 2026-12-16. Continue on `tonibohnlein/pypto` branch
`a5-fixpipe-quantization`, based on `a5-fixpipe-store-cast-main` at
`6cc040db8b86832eb4b07fbae139d205c7a22827`. The parent PR is
[hw-native-sys/pypto#3928](https://github.com/hw-native-sys/pypto/pull/3928).
Keep the quantization work separate. Leave the AutoLayout workspace untouched.
The existing checkout is `build_output/a5-fixpipe/build_output/a5-fixpipe-main`
relative to the original PyPTO workspace. If unavailable, clone this branch into
a dedicated directory and initialize submodules. Build in that checkout.

**Device work is paused.** The administrator may need to reboot the host.
Wait for confirmation that the device service is healthy before another run.
All physical execution must use TaskQueue, one automatically assigned device
per job. Keep compilation, fixture preparation, scoring and profiling analysis
outside the reservation. Use the assigned `TASK_DEVICE` and leave
`ASCEND_RT_VISIBLE_DEVICES` unchanged. Six recent jobs failed before kernel
execution on devices 0 and 1 with `rtSetDevice` error 507033 and `TsdOpen`
failure. No new row-wise physical results or performance claims are available.

## What is implemented

The existing opt-in `FoldFixpipeStoreCast` pass now handles nearest-even
saturating FP32 and INT32 accumulator stores to INT8 and UINT8 on A5. It also
accepts certain exact constant signed power-of-two scales for FP32.
`enable_fixpipe_store_cast` remains off by default. When enabled on Ascend950,
the pass runs after `CanonicalizeTileSlice` and before `LegalizeTileCast`.
Preserve explicitly authored intermediates, shared uses and platform checks.
See [pass design, numerical evidence and benchmark commands](en/dev/passes/21-fold_fixpipe_store_cast.md).
The last local validation recorded 1,187 Python tests and 10 C++ tests passing.
Earlier physical A5 synthetic projection speedups were 2.04–2.11×.

## Corpus and numerical findings

PyPTO-Lib revision `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f`.
Fresh lowering reached 363 of 440 model entries, all 63 selected examples
across both repositories and 203 of 205 PyPTO system fixtures. Full model
programs contained 596 byte casts, zero eligible byte folds and 19 BF16 folds
at six source locations. Unreached entries failed before the pass.

The independent row-wise investigation found 53 source sites doing row scaling,
nearest-even INT32 conversion, FP16 conversion and truncation to INT8.
There were 430 instances at 49 sites in IR, including five isolated sites.
Only the DSpark prefill indexer at line 628 traced to a local matrix product.
Its scale depends on a reduction over that product. The A5 store accepts a
scalar or per-column scale. Changing orientation alone does not solve the
dependency or scale precision. No row-wise rewrite has been added to the compiler.

Constructing `tile.quant` passed the operator checks at 42 sites (395 instances).
Four other sites have mismatched valid rows and three have insufficient
physical width for a 64-column read. Four sites have source evidence only.
The compiled A5 CPU simulator matched the current chain and `tile.quant` on all
32,768 synthetic inputs. Both differed from exact nearest-even rounding of
127x/m on 1,072 values, where m is the positive row maximum of absolute values.
For example, m = 15 and x = 7.5 give 63.499996185302734 in FP32, hence 63
instead of the exact answer 64. This is a stress set, not a model error rate.

## Resume here

1. Prioritize mathematical correctness. Distinguish preserving the declared
   FP32 sequence from implementing an explicitly exact quantization contract.
   Never silently change the rounding contract. The host integer reference
   agreed with rational arithmetic on another 131,072 values.
2. Recheck on healthy physical hardware. The CPU simulator retained extra
   FIXPIPE scale precision. The reduced-precision model agreed with all 13,440
   finite comparisons saved from `task_20261216_103612_10461045885`.
3. Evaluate a general SSA-based simplification to `tile.quant` separately from
   FIXPIPE eligibility. Prove equivalence, validate shapes, tails, zero and
   nonfinite handling, then benchmark. Avoid model names and arbitrary size filters.
4. Retain the existing row reduction and vector fallback wherever the necessary
   scale, source memory, layout or numerical proof is missing.
