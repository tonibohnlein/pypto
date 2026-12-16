# Main-side resolutions

[Full plan](plan.md) · [File manifest](files.csv)

The 15 paths below contain 31 conflict regions when merging the combined historical delta into main. Review the corresponding `build_output/a5-migration/p0/combined-conflicts.diff` in the new worktree. Recheck the other 60 concurrent clean textual merges for semantic drift. Include the Cube operand guards in `CheckCubeInstruction` from #3722. Resolve the backend before verifier construction. Extend the shared identity in runtime/jit_cache.py and carry physical NZ evidence per formal leaf as specified in F1–F3. Keep the extra state in `src/codegen/pto/pto_function_state.h`. See plan.md for build targets in both configurations.

| Path | What to preserve during integration |
|---|---|
| `python/pypto/ir/__init__.pyi` | Export both distributed-layout types and main's `check_backend_support`. Check the runtime module and stub together. |
| `python/pypto/ir/compile.py` | Pass the bound target and main's compile-only verification predicate. Keep the distinction between lower and compile. |
| `python/pypto/ir/distributed_compiled_program.py` | Keep `overload` and the immutable layout mapping. Verify metadata round trips. |
| `python/pypto/ir/pass_manager.py` | Thread input policy and host world size through both API levels. Preserve inherited backend selection and the verification pass immediately after the designated simplify step. |
| `python/pypto/runtime/debug/replay.py` | Keep argument parsing and layout preparation for directory inputs. Verify ordinary and prepared replay. |
| `python/pypto/runtime/distributed_runner.py` | Retain MPI ownership and lifetimes, SDMA and direct-MPI selection, and add rank-specific prepared-input residency and artifact validation. Validate worker compatibility before upload. |
| `src/ir/op/tensor_ops/memory.cpp` | Retain the span include and import shared tensor view predicates. |
| `src/ir/transforms/block_nz_tensor_views_pass.cpp` | Keep a single serialized `nz_tensor_views_blocked` contract. Review main's worker dispatch check in `src/ir/op/type_inference.cpp:2514` before changing the marker. Test legacy already-blocked IR and repeated lowering with target-specific windows. |
| `tests/ut/cpp/CMakeLists.txt` | Preserve tile storage and automatic naming targets alongside the solver, pass and probe targets. Use real core linkage and enable assertions. |
| `tests/ut/runtime/test_distributed_worker.py` | Keep the MPI validation, retry, overlap and copy lifetime tests and the selected-weight preparation and resident upload cases. |
| `include/pypto/codegen/pto/pto_codegen.h` | Keep the pimpl and function declarations. Put new state in main's `src/codegen/pto/pto_function_state.h`, an additional destination outside the donor path list. |
| `src/codegen/pto/pto_codegen.cpp` | Add the source and backing checks through `fs_->shape` and `fs_->tile`. Preserve main's loop-backedge and descriptor definition analysis. Keep a single valid-shape update implementation, the new explicit-flag parameter, per-use bounds and reset logic. |
| `src/backend/ascend/pto_ops_crosscore.cpp` | Use main's op rules together with the handoff contract and revalidate selected sources. |
| `src/ir/transforms/expand_mixed_kernel_pass.cpp` | Pass FIFO layout and source facts through `ControlFlowStmt::ForEachBody` so all bodies retain coverage. |
| `tests/ut/codegen/test_pto_codegen_cross_core.py` | Preserve main's FIFO wrap, ownership and group tests and add the donor's source/backing rejection cases. Deduplicate imports. |
