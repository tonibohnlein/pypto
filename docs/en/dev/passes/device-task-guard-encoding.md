# Measure the device cost of encoding the same synchronization schedule on 910B2

Use the accompanying `autosync-guard-encoding-device.tar.gz`. The archive is 366,459 bytes. Its SHA-256 is `9c689061f1713990f961b9575540e0086cf2bd18a24627031585fad191e54329`. It contains the emitted source fixtures and runners. The base PyPTO source revision is `4af86c21bad2c2fad751ba441d3a22591e2c1c33`; the candidate is the archived emitted source. Use the campaign's working A2/A3 environment, PTOAS 0.79, unchanged pypto-lib `182990263ee87ef29c835ead20a716e3f4aa3d19` and a reserved 910B2 card. Record the runtime, CANN, PTO-ISA, Simpler and compiler revisions. Run the source fixtures directly with native recompilation from C++ and independent runtime directories. Include the final compiler arguments, loaded kernel text hashes, text section bytes and native build wall time per arm.

The source kit is tracked at `tests/benchmarks/prefill_sync/guard_encoding/autosync-guard-encoding-device.tar.gz` on `codex/pypto-autosync-clean`. From a checkout containing this task, copy the archive to the campaign directory before running the commands below. Verify its SHA-256 against the value in this task.

## Fixtures and arms

Use the same two-layer weights and input seed in each block. Prefill is first128, batch 1. Decode uses both chunks at batch 17. A is the accepted rolled baseline. B changes the LM head's event IDs and folds identical command arms. Ap replays A's *same native object*. Each directory under `overlays` supplies replacements relative to the associated baseline runtime directory. Copy the baseline, overlay only those files and rebuild. Share the actual path only for A and Ap. Run one launch at a time and give each capture a new output directory.

Verify all input paths before preparing arms:

```bash
tar -xzf autosync-guard-encoding-device.tar.gz
cd guard-encoding
python tools/prepare.py
```

Run the included driver from the initialized project Python with LIBRARY exported to the absolute pinned pypto-lib checkout. Set PYPTO_REBUILD_FROM_PTO=0 and disable compilation caches shared between distinct runtime directories. Set CARD to the assigned device. Use --arm B for every frozen PyPTO directory, including A and Ap. Put the measurement label in --label, select the source through --runtime-dir, and use a fresh result directory per launch.

```bash
python tools/decode_replay.py --entry prefill --case first128 --layers 2 --arm B --label check --device "$CARD" --runtime-dir "$PWD/prefill-B" --seed 4107 --repeats 1 --capture --out "$PWD/results/prefill-B-4107"
python tools/decode_replay.py --entry decode --case b17 --layers 2 --rtol 0.05 --atol 0.05 --arm B --label check --device "$CARD" --runtime-dir "$PWD/decode-B" --seed 4107 --repeats 1 --capture --out "$PWD/results/decode-B-4107"
```

The decode **U** arm copies decode-A and changes only `residual_rms_cast` by unrolling its two visits. Compare U with decode-A and Ap on the residual leaf separately from the B contrast on LM head. Use `--label U --arm B --runtime-dir "$PWD/decode-U"`. Its view descriptors were generated at two layers.

For the independent GEMM, **P** peels the first visit of one reduction loop. **W** spends the original code growth budget on boundary specialization across multiple reductions. It saves 18,432 synchronization-only guard evaluations over 20 workers, while increasing emitted C++ by 6,966 bytes. Measure W and P independently against the same baseline and real native object sizes. Inputs are seeded FP16 ternary values with shapes [8192,8192] and [8192,1024]; the reference is an FP32 matrix product converted to FP16. The included driver checks every value exactly after poisoning the output. Give its existing case selector an isolated runtime directory for each arm:

```bash
for arm in A P W; do
  mkdir -p "gemm-run-$arm/persistent"
  ln -s "$PWD/gemm-$arm" "gemm-run-$arm/persistent/pypto"
  python tools/run_leaf.py persistent current --root "$PWD/gemm-run-$arm" --device "$CARD" --seed 4107 --launches 1
done
```

Repeat with seed 4111. Use the A root for Ap. For a timed standalone block pass `--capture --launches 1` and select the device task span inside the trace. The reference check and process startup are outside that span. Keep each capture's directory and execution separate. The period-two GEMM variant saved zero guard evaluations and added code on the host. The device comparison uses the two measured boundary encodings.

## Decision and return

Before timing, require both seeds 4107 and 4111 to pass the driver's per-output criteria with finite values and correct winning tokens on every row. Verify identical input digests, original payload operands, and that only the intended loaded kernel text differs for each arm. If the native compiler erases a change, record equivalence and omit that latency contrast.

Use --timing for Qwen timing launches after the checked runs. Measure 24 complete matched blocks per primary workload on a single card. Rotate arm order in balanced blocks. Exclude the declared warmups. For each launch record loaded object hashes, dispatch IDs, per-invocation task span for the changed kernel, sum of those spans, whole-entry makespan, and native text bytes. Keep worker duration separate from invocation span. For an isolated kernel record its launch span. Compute paired differences and 95% bootstrap intervals over complete blocks (10,000 draws), including Ap−A. Report a win separately for each endpoint only when the contrast clears its same-object noise and the changed object actually dispatched. Return raw records, hashes, numerical results, hardware/tool versions and a short report. No weights or compilation caches in the result archive.
