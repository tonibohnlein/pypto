# 910B2 device task for Qwen prefill synchronization controls

## Closed on 2026-12-11

Retain the production schedules for both kernels and end this device experiment. Neither control delivered a measurable entry-latency benefit in two-layer, batch-1 Qwen prefill at sequence length 128.

| Control | Endpoint | Physical cards | Pairs | Control − PyPTO, µs (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Cast loop-boundary flags | Isolated leaf | 3 | 96 | +0.013 [−0.077, +0.140] |
| LM-head publication delay | Isolated leaf | 4 | 96 | −1.265 [−2.398, +0.375] |
| Cast loop-boundary flags | Prefill entry | 3 | 65 | −8.703 [−19.833, +3.810] |
| LM-head publication delay | Prefill entry | 4 | 104 | −4.498 [−16.030, +4.540] |

These are swimlane timings. The estimate averages per-card median paired differences, pooling lanes on the same physical card before bootstrapping cards and then paired blocks. All four intervals include zero. Host replay shows that cast removed 240 guard evaluations at the cost of 80 extra flag pairs. LM head delayed publication enough to add 3,960 completion requirements at extraction. Both changes passed the device correctness checks. The timing results apply to these two protocols and this geometry.

The archive `run-qps-prefill-sync-controls-20261211.tar.gz` (SHA-256 `b146272f309292ec480f1d6cc609dd17649bd485e405b1b4b9f5158bc1b1678f`) contains the raw measurements, six verified sources and device report. The following sections preserve the original task at experiment commit `1ecc94918`.

## Original objective

Measure the cost of a loop-boundary flag protocol on `mlp_out_cast` and of delaying the first extraction in each four-load K-loop group on `lm_head`. The deliverable is a paired latency result for each change, with numerical checks and native evidence that the change survived compilation.

## Inputs and setup

Reserve eight 910B2 devices for up to eight wall-clock hours. Run one independent single-card experiment per device in the Run AA A2/A3 environment. Pin compiler 9524505ce, pypto-lib 182990263e and PTOAS v0.80. Use batch 1, two layers and first-chunk sequence length 128. Scalar GM DMA is off in both arms. The PyPTO reference uses Buffer IR, conservative_prefix and disjoint external buffers. Stock uses PTOAS insertion. Record the exact runtime, driver, CANN and compiler identities.

Fetch the experiment commit and extract its six generated C++ translation units into a new run directory. The source pack includes complete kernel entry wrappers. Run these commands once from an existing PyPTO clone. Distribute the verified, read-only inputs and use private writable directories for each device, arm and lane.

```bash
git fetch https://github.com/tonibohnlein/pypto.git refs/heads/experiments/qwen-prefill-sync-controls
git worktree add --detach ../prefill-controls-device FETCH_HEAD
cd ../prefill-controls-device
git rev-parse HEAD
git merge-base --is-ancestor 3f6848cbd HEAD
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

## Overnight allocation

Start the clock at the beginning of the grant. A lane is one kernel and one timing endpoint. Each primary pair runs on the **same physical card**. Record the mapping from these logical IDs to host, card serial and device ID. Spread replica cards across hosts when possible. Reserve host cores per runner, prepare models and compile before timing, and record clocks, throttling, resets, and concurrent load. Use one timing runner per card. If the grant is smaller than requested, keep both arms of each surviving lane together.

| Elapsed time | Cards 0–1 | Cards 2–3 | Cards 4–5 | Cards 6–7 |
| --- | --- | --- | --- | --- |
| 0:00–0:45 | All cards: source and native identity, numerical checks, warm-up, clock and timer check. Calibrate fixed cast batch length. Cross-check orchestration, launch dimensions and loaded binaries. | Same | Same | Same |
| 0:45–2:30, wave 1 | Isolated cast | Isolated LM head | Integrated prefill, cast-only overlay | Integrated prefill, LM-only overlay |
| 2:30–4:15, wave 2 | Integrated prefill, LM-only overlay | Integrated prefill, cast-only overlay | Isolated LM head | Isolated cast |
| 4:15–5:30 | Cast PMU | LM-head PMU | Cast integrated attribution and PMU | LM integrated attribution and PMU |
| 5:30–7:15 | Cast tail sensitivity | LM prefill geometry sensitivity | Integrated stock context and shared-host interference check | Conditional 64-row shared-B replication |
| 7:15–8:00 | All cards: finish complete blocks, reconcile counts and sources, reduce and verify the archive. Release the devices by the deadline. | Same | Same | Same |

The two waves give **four distinct cards per primary lane**. Use a different predetermined order seed per card. Exchange workloads at the boundary, including on cards that produced the fastest or slowest results. At 2:30 and 4:15 record completed pairs, correctness, A/A resolution and time remaining. If setup or model launches take longer than budgeted, use the secondary window for missing primary replicas or blocks first. End at the last complete balanced cycle. Record any lost card, partial lane or skipped secondary. Keep successful replicas even when another card fails. An early correctness failure quarantines the affected arm and its timings; continue independent lanes.

## Primary measurements

1. Use uninstrumented device latency of one production-geometry leaf as the isolated endpoint. In an integrated lane the primary endpoint is two-layer sequence-128 **entry makespan**. Record leaf wall extent separately from matched swimlane runs. Confirm exactly one leaf changed in each integrated contrast. Preserve the production input seed, descriptors, cold/warm policy and cache settings across arms. Reuse one common input per pair and log its seed.
2. In each wave target 24 complete paired blocks **per card**, split evenly between AB and BA (A = PyPTO, B = control). For example, randomize the order of each successive AB/BA pair of blocks, flip the initial order on the second replica, and save the schedule before timing. For cast, use a fixed count of serial device launches per timed sample, verify output outside the timed interval and divide by that count. Use the same batching for A/A. Keep model setup and native builds outside all timed intervals.
3. Run same-loaded-object A/A controls at the beginning and end of each card/lane, aiming for at least eight pairs in total. Retain per-launch or per-batch times, order, monotonic timestamp, card and block ID. Set time-based cutoffs in advance and record sample counts. Avoid extending only lanes showing a favorable effect.
4. Report per-card medians and paired differences in µs, **control minus PyPTO**. Give a 95% interval per card from whole paired blocks and an equal-card-weight summary per lane with a two-level bootstrap (cards, then blocks within card). Publish individual cards alongside that interval; four cards give limited information about card-to-card variation. Check order dependence, between-card sign reversals and A/A drift. A small effect comparable with A/A noise or inconsistent across cards is unresolved. A confidence interval crossing zero and an equivalence claim are different conclusions.
5. Collect event 2 (utilization) and event 4 (memory) in separate matched PMU launches after timing. Collect at least four paired samples per event and instrumented lane as time permits, alternating order. Verify the expected function IDs, core types and task rows. Report absolute total and pipe-busy cycles, request bytes, task counts and run-to-run spread. Preserve raw CSVs. Attribute traced integrated runs separately. Busy-cycle changes alone cannot price an individual guard, barrier or WAIT.

## Secondary measurements

- **Cast sensitivity.** Repeat the isolated contrast at 1 and 127 valid rows using the same 20-worker shape. Keep each geometry separate. Zero rows is a correctness control.
- **LM sensitivity.** Run the same single-leaf overlay at actual first-chunk length 256. Set both model maximum sequence length and requested chunk length to 256, and verify the achieved length from input descriptors and orchestration. Recompile the matched parent model, check that the supplied LM wrapper ABI and payload geometry still match, and report its launch count. A repeated 128-token workload must be labelled as a replication.
- **Context and interference.** Repeat the original stock vs PyPTO sequence-128 comparison as context. Stagger a quiet timing interval with the other runners on the same host paused, then repeat under concurrent load with a matched configuration. Report load conditions separately. If hosts are independent, use this window for stock context and A/A replication.
- **64-row shared-B follow-up.** Run AB already validated the new 128-row plan on 910B2. Repeating that lane is lower priority. For the unresolved 64-row shape, use the Run AB kernel and protocol if available, fetch compiler 519c018af from the AutoSync branch on the fork, and regenerate stock, old PyPTO and new PyPTO for that exact shape. Record the new route and replayed last-reader and alternate-slot obligations before interpreting it as the exact fix. Validate output and time new vs old and new vs stock separately on the same cards. Keep this as a separate GEMM result. If sources, tools or a verified new plan are unavailable, use the time for primary replication.

## Handoff

By hour eight return a short result table for the four primary lanes, one row per card and a combined row per lane; add A/A, stock and secondary results in separate tables. Include the commit IDs, launch geometry, native flags, loaded executable text hashes and instruction diffs, correctness receipts, pre-generated schedules, raw timing blocks, raw PMU files, exclusions and archival checksum. Report the net effect of the cast protocol and the LM publication delay, in isolation and in prefill. Run AB's per-operation cycle ratios are hypotheses; these controls do not assume a universal cost per guard. Preserve the smaller verified archive before releasing the machines.
