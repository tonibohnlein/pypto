# Independent review of the full migration from main

**Accepted for implementation planning on 2026-12-16.** Both reviewers examined the new [integrated plan](plan.md) and [historical file manifest](files.csv), requested revisions and then reviewed the changes. This decision covers the foundation and the A5 extension together on main `359070f35`. The earlier review of the incremental A5 plan alone is superseded.

| Reviewer | First review | Recheck |
|---|---|---|
| Compiler engineer | Three changes required in worker dispatch, deferred NZ handling and verification order | Accepted all three corrections. Donor solver remains locked. |
| Software architect | Two changes required in shared JIT identity and artifact compatibility | Accepted both corrections. Rechecked all 188 historical paths and Git line totals. |

## Resolved findings

1. **Worker dispatch and physical NZ.** In main `src/ir/op/type_inference.cpp:2452–2484,2514` a callee stamp controls shape translation. Restoring legacy IR removes the stamp. F1 now requires worker dispatch plus a true legacy stamp or proof on the individual tensor formal. Keep main’s ND actual, C0, physical shape, symbolic extent and ordinary-call checks. Add positive and negative mixed tuple cases to `tests/ut/ir/verifier/test_call_arg_layout.py`.
2. **AutoTile and deferred NZ.** The direct-store helper at `src/ir/transforms/auto_tile_matmul_l0_pass.cpp:839–866` can see a logical rank-five tensor when early blocking is deferred. F2 requires provenance before selecting physical axes, conservative handling of ambiguous stores, and end-to-end controls in the L0 pass suite. No schedule or cost retuning.
3. **Target lifetime and verification.** Resolve the effective backend before constructing frontend verifiers in `python/pypto/ir/pass_manager.py:265–282`. F3 preserves verification after simplify and adds capability and atomic-add tests for explicit and inherited targets.
4. **Shared JIT identity.** The AST and run-config paths both call `python/pypto/runtime/jit_cache.py:208`. F3 adds the optional policy in that shared function once, preserves prior tuple order and ABI stamps when absent, and checks disk and memory keys, bypass and provenance. The frontend and runtime tests cover both callers.
5. **Distributed artifacts.** Schema 4 can refer to external windows or to legacy selected layouts. In F4 distinguish them by external parameter metadata, validate the appropriate entry digest or layout records and marker, preserve old reloads, and test both layouts and windows together in schema 5.

## Checks and limits

The file guide and CSV agree on 188 unique paths. The scoped diffs cover 87 foundation, 132 incremental A5 and 186 combined paths. The two cancelled target-spec files retain main. All 15 files with textual conflicts have explicit dispositions. The [additional destination manifest](destinations.csv) identifies 12 current-main files and four proposed splits outside donor history. Historical and prospective file counts serve different purposes.

The static checks verified Git ancestry, path sets, line counts, main and final blob IDs, the two solver locks, manual resolution coverage, local document links and Bash syntax. They did not run compiler or device experiments. P0 evidence predates this review and is a baseline only. Implementation, build configurations, numerical correctness, parity, performance and code review remain gates for the actual port.
