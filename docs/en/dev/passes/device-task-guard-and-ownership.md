# 910B2 device task — Qwen ownership and loop guard encoding, Order 6

Run the matched experiments below on one 910B2 card. This Markdown file is sufficient to start. The qualified runtime sources, host receipts and replay tools are in the AutoSync branch.

## Fetch the qualified sources

Set `PYPTO` to an existing PyPTO Git clone and `RUN` to an absolute path for a new run directory. Use unchanged pypto-lib at `182990263ee87ef29c835ead20a716e3f4aa3d19`. Build or install PyPTO at `95bc2fcf2e246443158d6e6c075fac57a5585789` with a compatible A2/A3 TensorMap runtime. The archive hash pins the exact device inputs as the branch advances.

```bash
set -eu
mkdir "$RUN"
cd "$RUN"
git -C "$PYPTO" fetch --no-tags https://github.com/tonibohnlein/pypto.git refs/heads/codex/pypto-autosync-clean
git -C "$PYPTO" cat-file blob a90e12cabe011ecb6e59b296d81196e51e15eadd > order6-sources.tar.xz
echo '46fb35b821525f5bad691088f1c0a657ede6075b014a476aef6d70704bce226d  order6-sources.tar.xz' | sha256sum -c -
tar -xJf order6-sources.tar.xz
sha256sum -c SHA256SUMS
```

Export `LIBRARY` pointing to the pinned model checkout, `CARD` to the card number, `RESULTS` to an absolute output directory and `PYPTO_REBUILD_FROM_PTO=0`. Compile the supplied sources on the runner. Record runtime, driver and CANN revisions, native build seconds, executable text size and hashes for every loaded orchestration and kernel object. Give each geometry and arm its own runtime/cache directory. Map the same-object control to the current directory and its actual objects. Find the qualified directories in `evidence/geometry-sources.json`.

| Contrast | Compare | What it measures |
|---|---|---|
| Prefill ownership | `current` vs `before` | Same compiler and entry checks. The before build disables only managed private-table dependency preparation. Prefill changes the orchestrator and two partial-attention endpoints. Batch-17 decode is a same-source control. |
| Prefill guard encoding | `projection` and `rms` each vs `current` | One substituted leaf per arm, out_proj_aiv or rms_recip. |
| Prefill loop-return flags | `q_proj_prime` vs `q_proj_rolled` | Both arms target the same rolled projection schedule. |
| Decode | `prime_q_seed`, `prime_residual`, `phase` vs `current` at 40 layers | Changes one emitted kernel per arm. At two layers use the available `prime_q_seed` and `prime_mlp_out_seed` arms. |
| Baselines | Qwen `current` vs `stock`, and `persistent/pypto` vs `persistent/stock` | Whole-entry reference and separate persistent GEMM control. |

Each model directory's `manifest.json` pins the changed files. If the native compiler erases a difference, report that contrast as native-equivalent. The before arm is a fresh controlled ablation. Its source patch and extension hashes are in `evidence`. Verify the historical comparison separately if quoting it.

The host replay found 4,800 → 4,080 sync-only condition evaluations for projection, and 1,386 → 1,386 for RMS. Across 40 sampled projection invocations, rolling and then priming q_proj reduced evaluations from 31,520 to 28,320. Production q_proj evaluated 400. Measure the rolled-to-prime comparison separately from the production baseline. The primed schedules can execute more flag commands. Include native text and device timing in any promotion decision.

## Check outputs and dispatch first

Use batch-one prefill at first128 and first256 and batch-17 decode, at both two and 40 layers. Use seeds 4107 and 4111 and three repeats. Require finite outputs, zero elements outside the elementwise bound `atol + rtol * abs(reference)`, and matching winning tokens on every row. Set both tolerances to 0.005 for prefill and 0.05 for decode. Report failures per arm including stock and save failing outputs. Check identical input digests within geometry and seed. Use a single launch stream per runtime directory.

```bash
python tools/qwen_harness.py --arm B --label current --entry prefill --case first256 \
  --layers 40 --seed 4107 --repeats 3 --capture --device "$CARD" \
  --runtime-dir "$PWD/prefill/current" --out "$RESULTS/first256-current-check"

python tools/decode_replay.py --arm B --label current --entry decode --case b17 \
  --layers 2 --seed 4107 --repeats 3 --capture --rtol 0.05 --atol 0.05 \
  --device "$CARD" --runtime-dir "$PWD/decode2/current" --out "$RESULTS/decode2-current-check"

python tools/run_leaf.py persistent current --root "$PWD" --device "$CARD" --launches 1 --capture
```

Use `--arm R` for stock Qwen, `--arm Bp` for the same-object label, and `--arm B` for the other Qwen source arms. Confirm first128 skips partial attention. Capture the partial path at first256 and count visits to the same table generation. To establish inter-visit reuse, require at least two chunk visits. Identify the writer completion before reader pickup and the reader completion before the next overwrite to the extent visible in the trace. Report any unobservable edge or unexercised path.

## Measure and return

Use 24 paired blocks per primary contrast on a single card with balanced arm order. Separate warmups and keep the timed launches serial. For Qwen pass `--timing` in place of `--capture`, use one repeat and a fresh output path for each launch. Measure changed-leaf invocation spans, partial attention and integrated first256; retain first128 and the same-object control. Include the two-visit decode residual and the persistent GEMM exact numerical control. Report paired median differences with 95% whole-block bootstrap intervals (10,000 draws), per-arm failures and trace exclusions. Preserve loaded hashes, raw samples, capture traces, correctness results and version metadata. Leave defaults unchanged pending review of correctness, latency and integrated regressions.
