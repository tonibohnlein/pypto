# Measure two-visit loop specialization on a 910B2

Measure the Qwen decode `residual_rms_cast` leaf at two layers and batch 17. The host replay of the 40-layer build eliminated the residual loop's sync-only guard tests at identical payload and hardware-command order. The candidate duplicates the body, so the native compiler and device decide whether smaller dynamic control outweighs larger code.

Place the separately supplied `gate5-loop-phase-device.tar.gz` in a fresh directory. Its SHA-256 is `aa0457d5763a717f79d0a6f5b96a1ea03930a2c8055e9329701f15970d706f0b`. It contains the full decode-A sources, B and P wrapper overlays, the reference runner, host arm receipts and a file manifest. It needs no unpublished compiler changes to generate its inputs. Use a compatible production PyPTO runtime (sources were generated from branch base `3f53aaf21` plus Gate 5), PTOAS 0.79, and unchanged pypto-lib `182990263ee87ef29c835ead20a716e3f4aa3d19`. Set LIBRARY to the absolute path of that checkout.

```bash
tar -xzf gate5-loop-phase-device.tar.gz
cd gate5-loop-phase
sha256sum -c SHA256SUMS
cp -a decode-A decode-B
cp -a decode-A decode-P
cp -a overlay-B/. decode-B/
cp -a overlay-P/. decode-P/
export PYPTO_REBUILD_FROM_PTO=0
```

A is the matched rolled plan, B specializes the two visits, P is the production plan, and Ap reuses the actual decode-A runtime directory and native objects. Compile all three on the same toolchain with independent binary caches. Record compiler arguments, per-arm native build time, loaded executable text hashes and text sizes. Confirm that only the residual leaf can differ and that all other kernels and orchestration have identical executable text. If B has identical executable text to A or P, report native equivalence for that comparison and skip its timing.

Use the assigned card in CARD. Check A, B and P with seeds 4107 and 4111, three repeats per seed and arm. Use the harness's decode criteria, finite outputs, matching winning tokens, and matching input digests. Preserve failing tensors. One example invocation follows.

```bash
python tools/decode_replay.py --entry decode --case b17 --layers 2 \
  --arm B --label A --device "$CARD" --runtime-dir "$PWD/decode-A" \
  --rtol 0.05 --atol 0.05 --seed 4107 --repeats 3 --capture \
  --out "$PWD/results/check-A-4107"
```

Use `--arm B` for every arm. Select the sources through `--runtime-dir` and put the measurement arm in `--label`. Verify the hashes of the native objects actually loaded on each launch. Retain a named dependency capture per distinct object and verify the residual leaf executes at that geometry.

After correctness and native attribution pass, run 24 paired blocks on one reserved card, serially, with one launch per arm per block. Balance the orders A/B/Ap/P, B/P/A/Ap, Ap/A/P/B, P/Ap/B/A. Use fresh result directories, `--timing --repeats 1`, and keep warmups separate. For each block, sum the named residual invocation spans (last worker end minus first worker start for each invocation). Report the median paired B−A, B−P and Ap−A differences and 95% whole-block bootstrap intervals with 10,000 draws, alongside the individual invocation distributions. Whole-entry makespan is secondary. Report an unresolved result if a difference is control-sized. Return receipts, raw timings, native sizes and hashes, captures, numerical checks, toolchain pins, exclusions and incident notes. A separate outer-loop drain experiment changes the command schedule and has no arm in this task.
