# 910B2 device task for Qwen prefill synchronization controls

Measure the cost of a loop-boundary flag protocol on `mlp_out_cast` and of delaying the first extraction in each four-load K-loop group on `lm_head`. The deliverable is a paired latency result for each change, with numerical checks and native evidence that the change survived compilation.

## Inputs and setup

Use one 910B2 card and the Run AA A2/A3 environment. Pin compiler 9524505ce, pypto-lib 182990263e and PTOAS v0.80. Use batch 1, two layers and first-chunk sequence length 128. Scalar GM DMA is off in both arms. The PyPTO reference uses Buffer IR, conservative_prefix and disjoint external buffers. Stock uses PTOAS insertion. Record the exact runtime, driver, CANN and compiler identities.

Fetch the experiment commit and extract its six generated C++ translation units into a new run directory. The source pack includes complete kernel entry wrappers. Run these commands from the experiments checkout.

```bash
git fetch https://github.com/tonibohnlein/pypto.git refs/heads/experiments/qwen-prefill-sync-controls
git worktree add --detach ../prefill-controls-device FETCH_HEAD
cd ../prefill-controls-device
git rev-parse HEAD
KIT="$PWD/tests/benchmarks/prefill_sync/paired_controls"
RUN="$PWD/build/prefill-control-device"
mkdir -p "$RUN/sources"
tar -xzf "$KIT/sources.tar.gz" -C "$RUN/sources"
(cd "$RUN/sources" && sha256sum -c "$KIT/SHA256SUMS")
```

The primary contrast is `control` minus `pypto` within each leaf. Positive microseconds mean the control is slower. Use the stock source as a separate context arm. Host checks can be reproduced with `PYTHONPATH=tests/ut/ir python tests/benchmarks/prefill_sync/paired_controls/replay.py "$RUN/sources" "$RUN/replay"`.

| Leaf | One change from PyPTO | Production host replay |
| --- | --- | --- |
| mlp_out_cast | Prime the V→MTE2 ID0 return before the loop, use an unconditional wait/set in its body and drain it at exit. Other event directions retain their schedules. | Over two 20-worker launches, 244→324 flag pairs, 564→324 sync-only guard evaluations, identical payload order and completion requirements, 40 barriers in both. |
| lm_head | Move the MTE2→MTE1 ID0 SET from immediately after the activation load to immediately after the following weight load. | Over 24 workers at batch 1, exactly 3,960 additional MTE2 completion requirements at TEXTRACT. Each arm executes 159,816 flag pairs, 24 barriers and 154,464 sync-only guard evaluations. |

## Build and correctness

1. Compile the pinned production prefill model using the Run AA runtime harness. Save its kernel config, orchestration, inputs and native compile/link flags. Clone the PyPTO artifact directory per contrast. Overlay only `kernels/aiv/mlp_out_cast.cpp` or `kernels/aic/lm_head.cpp` from the selected arm and force a native rebuild of that leaf with the same flags. Disable regeneration from PTO and use separate binary cache paths. Verify all other loaded kernel and orchestration hashes agree within each primary pair.
2. Record overlay source SHA-256, native object SHA-256, executable text hash, size, disassembly and the actual loaded object for each variant. Inspect V→MTE2 flags and branch placement on cast, and ordering of both TLOADs and the ID0 SET on LM head. If executable text is identical, report native equivalence. If the intended instruction change is absent or other native differences are substantial, describe them before interpreting timing.
3. Run each supplied wrapper with the production runtime tensor descriptors and launch geometry. Capture the same real inputs for the leaf comparisons. For cast use 20 logical AIV workers, valid rows 128 and offset 0. Compare both outputs (done row and BF16 window) and check sentinel padding. Also check 0, 1 and 127 valid rows for correctness, including preservation of untouched rows. For LM head use 24 logical AIC workers and batch 1. Compare the FP32 logits. Restore identical buffers before each arm; require output agreement with the incumbent on deterministic inputs and the existing model golden checks. Retain any mismatch.

## Timing and evidence

- Time each isolated leaf with PMU and tracing disabled. Warm up all binaries, then collect 24 balanced paired blocks with alternating AB/BA order. For short cast launches, calibrate a fixed serial batch large enough to exceed timer resolution; use the same batch size and timed boundary in both arms and report per-launch microseconds. Capture an identical-object A/A pair to measure the resolution of the harness. Keep stock reference timings separate.
- Confirm in production with two independent single-leaf overlays at the same prefill shape. Report leaf wall extent and integrated prefill makespan separately. Collect any swimlane attribution in a separate matched run. Record per-block measurements, paired median difference and a 95% bootstrap interval resampling whole blocks. Report effects comparable to the A/A spread as unresolved.
- In separate matched runs collect absolute total, scalar, vector or cube, MTE1, MTE2 and MTE3 busy cycles and main read/write requests for the actual function ID and core type. Retain the reporting task counts and raw CSVs. Counters support interpretation; they do not measure cycles spent at an individual WAIT.
- Return a short report, correctness outputs, native identities and instruction diffs, raw timing blocks, A/A results and PMU CSVs. A faster cast control measures the net trade between flags and guards. A slower LM control measures the cost of the later publication across its repeated sites. Keep results for each leaf separate from end-to-end model latency.
