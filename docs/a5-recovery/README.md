# Resume A5 AutoLayout development after a server restart

Snapshot taken 16 December 2026. **Continue on `native-auto-layout-a5-calibration` at `2851f7051ee3d98c858868f36da28ed057977891`.** This recovery branch adds documentation and measurement records only. Keep it separate from the feature and from any future upstream PR. The original conversation is unnecessary.

## First actions

1. The server reported critical cards. Wait for the operator to confirm recovery before any NPU dispatch. Leave unrelated workspaces and jobs alone. There is no pending AutoLayout job to resume.
2. If the original workspace survived, look for `build_output/a5-calibration` under the outer PyPTO checkout. The outer checkout was detached. Enter the calibration checkout and check `git status -sb`, `git worktree list`, `git rev-parse HEAD`, and `git submodule status`. Preserve any unrelated files. If the branch advanced, compare against the snapshot before making changes.
3. Read the repository's `AGENTS.md`, `.claude/CLAUDE.md`, relevant rules and local testing workflow. Build in this checkout. Use local limits from `.claude/skills/testing/load-env.sh` and explicit job counts. Never transplant compiled libraries between worktrees.
4. The main compiler work has been reviewed, committed and pushed. The last activity was validating benchmark coverage, investigating failures and updating [RFC #3538](https://github.com/hw-native-sys/pypto/issues/3538). The RFC includes both sets of results below. Avoid reposting them.

If the checkout was lost, run the following from a fresh parent directory. Stop on a revision mismatch and inspect the new commits.

```bash
set -e
git clone --branch native-auto-layout-a5-calibration https://github.com/tonibohnlein/pypto.git a5-calibration
cd a5-calibration
git rev-parse HEAD
test "$(git rev-parse HEAD)" = 2851f7051ee3d98c858868f36da28ed057977891
git submodule update --init --recursive
test "$(git -C runtime rev-parse HEAD)" = 9302b0346dfc7fcbe209c5ec5f00b045b36cfb50
cat runtime/pto_isa.pin
git clone https://github.com/hw-native-sys/pypto-lib.git build_output/pypto-lib
git -C build_output/pypto-lib checkout --detach 77d40edbc69c5d20232ec5f0c590e5fb41a4e16f
git show origin/recovery/a5-autolayout-20261216:docs/a5-recovery/README.md
```

The measured configuration was physical Ascend950PR, firmware 9.2.0.103.201, CANN 9.3.0-beta.1, PTOAS 0.80, PTO-ISA `01439aa71c1affc1751d60efa55324978bcfc533`, ONBOARD and the PYPTO memory planner. Verify the installed toolchain, pinned headers and the actual imported `pypto.pypto_core.__file__`. The original extension SHA-256 was `fe9688731286f4fc8c081800d97eaa228575d8bc59e4f7adfbf3e043f4a6d686`. A rebuilt extension may have a different hash.

## Device policy for this machine

All NPU access goes through TaskQueue. Keep the NPU free during source preparation, compilation, CPU reference generation and postprocessing. Prepare both arms off-card and ensure the dispatch worker rejects compilation on a cache miss. Use one automatically assigned reserved card and only the logical device supplied by the queue. Never set or unset `ASCEND_RT_VISIBLE_DEVICES`. Do not run NPU programs directly, invoke `npu-lock`, nest submissions, or probe cards outside the queue.

```bash
export PATH="$PATH:/var/lib/taskqueue/bin"
export TASKQUEUE_CONF=/var/lib/taskqueue/taskqueue.conf
task-submit --list
```

If the shared queue mount or broker is absent after the reboot, wait for the administrator. The default runtime is 300 seconds with a hard cap of 3600. Split longer runs. The diagnostic dispatch at the end of this document requires the original local archive, a healthy server, successful off-card checks, and an unused output directory. Do not execute it blindly. Read `device.sh` and `check.py` first. Verify the granted logical device inside the job and use `--device auto`.

## Where development stands

- The opt-in strategy keeps layout choices global. The treewidth dynamic program is intentionally unchanged. Do not change the solver. Keep AutoTileL0 co-optimization deferred and unrelated optimization work separate.
- [The last change](https://github.com/tonibohnlein/pypto/commit/2851f7051ee3d98c858868f36da28ed057977891) composes Vec-to-Cube inputs using target capabilities. Legal producer implementations, shared packs and transfers enter the same optimization problem. Preserve capacity, lifetime and sharing constraints. Dtype and geometry checks need a hardware or lowering justification. Avoid case-specific tuning for the benchmark kernels.
- Start in `src/ir/transforms/auto_layout/` and `src/backend/ascend/ascend_layout_spec.cpp`. Read the [original design brief](vec-cube-design.md), [cost model](../en/dev/codegen/auto-layout-cost-simplification.md), [A5 route calibration](../en/dev/codegen/a5-vec-to-mat-calibration.md) and [FP8 handoff design](../en/dev/codegen/a5-fp8-vec-to-cube-layout-design.md). The brief predates implementation. The code and new benchmark records supersede its future-tense language.
- The clean port is paused. Its base is upstream main `359070f35147a05eb5cedc8c0735e88acdfcad26`. The local `native-auto-layout-a5` has no unique changes. [The reviewed full migration plan](migration/plan.md) covers both the original [PR #3539](https://github.com/hw-native-sys/pypto/pull/3539) and the A5 extension. P0 was complete. Before resuming, refresh the [file map](migration/files.md) for the delta from donor `bb1cb190c` to `2851f7051`. Do not start porting until requested.

## Measurements and limits

All 12 previous wins reproduced and three previous unresolved results remained unresolved. All 26 repeated paired builds preserved their respective caller C++ and in-core binaries. Fifteen changed between strategies and eleven remained identical. Across the wider standard-flag set there were 34 wins, six unresolved and zero resolved losses in 40 overlapping cases. These include extracts and shape variants. They do not establish whole-model speedups.

- [Qwen GDN results and method](rfc-update.md) and [DeepSeek and Qwen kernel results](rfc-kernels.md) mirror the public follow-up. The RFC subset contains 12 wins and four unresolved comparisons. Its four-query DeepSeek scorer is fastest at N=128. The larger percentage at N=64 is relative to a slower baseline.
- [Results](measurements/results.csv), [previous comparison](measurements/retention.csv), [binary preservation](measurements/preservation.csv), [changed binaries](measurements/changed_binaries.csv), [coverage](measurements/coverage.csv) and [all standard timing samples](measurements/samples.csv) are archived here. The raw column is a case identifier from the original workspace. Recompute using [these instructions](measurements.md) without hardware.
- [Failure ledger](measurements/failures.csv) supersedes the coarse coverage labels. Default and AutoLayout share every one of the 39 original blockers. Of 24 early failures, 15 were specialization, three imports, three static stride errors and three out-of-bounds slices. Correcting import order recovered one unchanged program. Four later failures were Cube-to-Vector promotion, two were identical VPTO inputs exhausting the PTOAS VMI budget of 288. Investigate those in the shared passes or tooling before changing AutoLayout.

## Next bounded investigation

Nine GLM 5.3 Flash programs hit 900-second stock CANN compilation timeouts in both modes. [Helper hashes](measurements/cce.csv) show identical C++ in six pairs. A compiler trace stopped in HiIPU Vector Function Fusion. On five representative Default helpers, adding only `-mllvm -cce-vf-enable-vf-fusion=false` to `-O3 -g` reduced compilation to 2–11 seconds. Applying it selectively built all 18 arms. Keep this diagnostic isolated. Do not change global flags.

Previous selective `-O1 -g0` runs passed eight references. Sparse decode produced 10,066 NaNs among 16,384 values in both strategies, despite finite reference and input scales. See [diagnostic results](measurements/diagnostic_comparisons.csv) and [binary matching](measurements/diagnostic_match.csv). Exclude this case from performance claims. New fusion-disabled builds passed host loading but TaskQueue assigned a card that failed during initialization with ACL 507033 before dispatch. Treat this separately from kernel correctness.

If continuing that investigation after hardware recovery, validate the new binaries first, then isolate sparse decode with one selected row, controlled scales and zero-query inputs. Compare with the independent dequantized reference. Preserve wrong results and logs. A second unresolved issue is AICPU 507018 on the first Default dispatch of the Qwen 14B A8W8 parent. Only its isolated gate has a verified speedup.

If local files survived, the suite is `build_output/bench-2851f7051` under the calibration checkout. Inspect `docs/report.md`, `audit/docs/investigation.md`, `tests/benchmarks/audit/`, `audit/jobs` and `audit/vf/`. Local snapshots are under `build_output/recovery-20261216`. The following commands describe the existing prepared workflow. Run from the calibration root only after checking for prior outputs. Rebuild in a fresh destination if anything changed.

```bash
set -eo pipefail
export SUITE_OUT="$PWD/build_output/bench-2851f7051"
source build_output/lib-benchmark/tests/benchmarks/setup.sh
export run="$suite/tests/benchmarks" audit="$suite/audit" ar="$suite/tests/benchmarks/audit"
export jobs="$(cat "$audit/jobs")"
for n in $jobs; do
  test ! -e "$audit/vf/$n/original_default.pt"
  python "$ar/check.py" audit "$n"
done
# Only after the server operator clears hardware use
task-submit --device auto --max-time 300 --timeout 0 --run 'bash "$ar/device.sh"'
python "$ar/validate.py"
```

The GitHub snapshot omits local caches, generated binaries, tensor fixtures and machine logs. If those are gone, restore the local benchmark archive if available or rebuild fixtures from the pinned sources. A missing cache is a reason to stop the dispatch and rebuild off-card.
