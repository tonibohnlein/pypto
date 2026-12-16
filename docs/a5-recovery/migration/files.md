# File-by-file port from main

[Implementation order](plan.md) · [CSV with blob IDs, hunk anchors and destinations](files.csv) · [Conflict guide](conflicts.md) · [Additional destinations](destinations.csv) · [Reviews](reviews.md)

Each historical path occurs once. Sections name the applicable review responsibilities. Read every section listed for a shared file. The first integration includes F1–F4 and P1–P2 together. For the two unchanged rows the intermediate changes cancel. The separate destination table in the plan accounts for files outside both histories.

## Foundation (56)

| Path | Sections | Decision | Foundation | A5 | Main-specific resolution |
|---|---|---|---|---|---|
| `include/pypto/backend/common/lowering_options.h` | F2 | port | Expose optional AutoLayout pass, intermediate reselection and deferred blocking through backend lowering options. Default options are inert. | — | — |
| `include/pypto/ir/function.h` | F1,F2 | port | Define the versioned HOST input attribute. Consolidate the legacy NZ key with main’s existing tensor_view_semantics constant. | — | — |
| `include/pypto/ir/transforms/auto_layout/writer.h` | F2 | port | Expose assignment application and the validated same-extraction writeback interface including result geometry propagation. | — | — |
| `include/pypto/ir/transforms/pass_properties.h` | F2 | port | Register required and preserved properties for the new passes. Check against main’s verifier and pass schedule. | — | — |
| `include/pypto/ir/transforms/passes.h` | F2 | port | Declare AutoLayoutOptions, preparation and entry points with the final model types and use horizon. | — | — |
| `include/pypto/ir/transforms/utils/declared_allocation.h` | F1 | port | Expose declared allocation lookup for aliases. Share one physical identity between accounting and allocation. | — | — |
| `include/pypto/ir/transforms/utils/implicit_vec_scratch.h` | F1 | port | Share implicit vector scratch shape and type derivation between planning and memory initialization. | — | — |
| `include/pypto/ir/transforms/utils/memref_utils.h` | F1 | port | When replacing strides or validity, preserve the entire TensorView including blocked state. | — | — |
| `include/pypto/ir/transforms/utils/tensor_view_semantics.h` | F1 | port | Keep logical and physical NZ separate. Add the blocked predicate, legacy restore declaration and shared window semantics with a single key. | — | — |
| `include/pypto/ir/type.h` | F1 | port | Extend TensorView constructors and state with a trailing default-false nz_blocked flag while retaining main’s other fields. | — | — |
| `include/pypto/ir/type_inference.h` | F1 | port | Clarify logical and physical axis semantics alongside the corresponding source predicate. | — | — |
| `python/bindings/modules/ir.cpp` | F1 | port | Update both TensorView construction paths and expose nz_blocked with an optional default preserving old calls. | — | — |
| `python/pypto/_function_attrs.py` | F4 | port | Expose the shared auto_layout_host_inputs spelling and export it for metadata readers. | — | — |
| `python/pypto/ir/__init__.py` | F3,F4 | port | Export strategy policy and both distributed input types, retaining check_backend_support. | — | — |
| `python/pypto/ir/__init__.pyi` | F3,F4 | edit | Match the runtime exports for policy and distributed inputs. Keep main’s capability symbols. | — | Export both distributed-layout types and main's `check_backend_support`. Check the runtime module and stub together. |
| `python/pypto/ir/_compile_contract.py` | F3 | port | Retain the kernel-only check for explicit communication contexts alongside newer contract validation. | — | — |
| `python/pypto/ir/_distributed_input_layout.py` | F4 | port | Port immutable logical/prepared weight descriptions, slot/topology validation, records, marker invalidation and binding. | — | — |
| `python/pypto/ir/compiled_program.py` | F4 | port | Compare public and lowered inputs, prepare reusable weights once and honor byte-identical layouts and user output aliases. | — | — |
| `python/pypto/ir/distributed_compiled_program.py` | F4 | edit | Disambiguate schema 4 by external windows, verify marker or digest, and preserve schemas 3 and 5 with topology and immutable slot validation. | — | Keep `overload` and the immutable layout mapping. Verify metadata round trips. |
| `python/pypto/ir/param_info.py` | F4 | port | Preserve element type, artifact C0 and byte order during ND/NZ conversion. Reject incompatible blocking. | — | — |
| `python/pypto/ir/pass_manager.py` | F3 | edit | Expose Default, AutoLayout and AutoLayoutIntermediates plus frozen InputLayoutPolicy. Resolve the effective backend before creating frontend verifiers. Preserve planner and frontend order. | — | Thread input policy and host world size through both API levels. Preserve inherited backend selection and the verification pass immediately after the designated simplify step. Resolve the effective backend before creating any frontend verifier. |
| `python/pypto/ir/type.py` | F1 | port | Propagate the keyword-only blocked flag and validate layout requirements. Keep existing default construction. | — | — |
| `python/pypto/jit/cache.py` | F3 | port | Forward policy to runtime/jit_cache.py shared identity. Preserve dep_layouts insertion, ABI stamps and no-policy key. | — | — |
| `python/pypto/language/parser/type_resolver.py` | F1 | port | Accept only a literal boolean nz_blocked and retain existing annotation checks. | — | — |
| `python/pypto/language/parser/type_semantics.py` | F1 | port | Carry blocked state through parser-side view reconstruction. | — | — |
| `python/pypto/language/typing/type_utils.py` | F1 | port | Preserve blocked state when stripping a valid shape for typing. | — | — |
| `python/pypto/pypto_core/ir.pyi` | F1 | port | Add the TensorView property and constructor keyword to the native stubs. | — | — |
| `python/pypto/runtime/_dep_gen_capture.py` | F4 | port | Prepare dispatch inputs from artifact metadata during dependency capture while preserving the reference tensors. | — | — |
| `python/pypto/runtime/bench.py` | F4 | port | Prepare offered weights once per entry before timing. Preserve chip callable and distributed paths. | — | — |
| `python/pypto/runtime/debug/replay.py` | F4 | edit | Use directory preparation for dispatch, preserve validation inputs and output identity, retain main’s dump parsing. | — | Keep argument parsing and layout preparation for directory inputs. Verify ordinary and prepared replay. |
| `python/pypto/runtime/distributed_runner.py` | F4 | edit | Snapshot topology and manage rank-aware resident prepared tensors and address ranges. Preserve MPI lifetime, launch and copy behavior. | — | Retain MPI ownership and lifetimes, SDMA and direct-MPI selection, and add rank-specific prepared-input residency and artifact validation. Validate worker compatibility before upload. |
| `python/pypto/runtime/runner.py` | F3,F4 | port | Carry the policy through run/compile options, prepare directory arguments and separate mutable dispatch buffers from reference inputs. | — | — |
| `src/backend/ascend/ascend_lowering_passes.cpp` | F2 | port | Wire early prepare/block and optional post-inference AutoLayout plus final blocking. Preserve every other main pass in order. | — | — |
| `src/backend/ascend/pto_ops_elementwise.cpp` | F1 | port | Print actual SSA types for scratch and source independently in the packed elementwise path. | — | — |
| `src/ir/op/tensor_ops/memory.cpp` | F1 | edit | Gate physical NZ slice geometry on proven blocked state. Preserve logical windows and span diagnostics. | — | Retain the span include and import shared tensor view predicates. |
| `src/ir/op/type_inference.cpp` | F1 | port | Interpret physical axes only when the tensor is blocked. Carry worker and legacy flags through tuples, check each physical formal separately, and preserve main’s ND actual, shape and C0 requirements. Extend test_call_arg_layout.py. | — | — |
| `src/ir/serialization/deserializer.cpp` | F1 | port | Read the optional nz_blocked key and default absent fields to false before legacy restoration. | — | — |
| `src/ir/serialization/serializer.cpp` | F1 | port | Emit nz_blocked when true. Preserve old unmarked encoding and round-trip paired with deserialization. | — | — |
| `src/ir/transforms/auto_layout/auto_layout_pass.cpp` | F2 | port | Validate options, extract with identity bindings, solve, handle writeback failures and publish versioned HOST slot decisions. | — | — |
| `src/ir/transforms/init_memref.cpp` | F1 | port | Use declared allocation and implicit Vec scratch helpers. Keep storage size, aliases and backend-dependent scratch consistent with costing. | — | — |
| `src/ir/transforms/materialize_tensor_strides_pass.cpp` | F1 | port | Update strides on a copy of the view so layout and nz_blocked survive materialization. | — | — |
| `src/ir/transforms/python_printer_expr.cpp` | F1 | port | Print physical NZ result annotations for tensor.create and tensor.view so parsed IR retains the correct coordinates. | — | — |
| `src/ir/transforms/python_printer_type.cpp` | F1 | port | Print nz_blocked=True only for physical NZ types. | — | — |
| `src/ir/transforms/simplify_pass.cpp` | F1 | port | Preserve complete view state when simplifying stride and valid shape expressions. | — | — |
| `tests/ut/codegen/test_fp4_packed_gm_expand_codegen.py` | F2 | port | Run dense DN packed FP4 conversion checks under both Default and AutoLayout across supported planners. | — | — |
| `tests/ut/ir/test_compiled_program.py` | F4 | port | Verify prepared NZ honors serialized block widths, including FP32 and INT32. | — | — |
| `tests/ut/ir/test_distributed_compiled_program.py` | F4 | port | Test legacy and selected reload, external windows, topology, stale metadata and invalid records. | — | — |
| `tests/ut/ir/transforms/auto_layout_test_utils.py` | F2 | port | Expose the shared helper that runs through AutoLayout and asserts the pass is present. | — | — |
| `tests/ut/ir/transforms/test_auto_layout_wrapper_results.py` | F2 | port | Test tuple and SPMD wrapper layout propagation without changing caller geometry. | — | — |
| `tests/ut/ir/transforms/test_pass_manager.py` | F3 | port | Check both opt-in strategies and Default, compact shared rows, runtime joins and main’s verification settings. | — | — |
| `tests/ut/jit/test_cache.py` | F3 | port | Check in-memory and persistent specialization identities for permission, reuse and horizon changes. | — | — |
| `tests/ut/jit/test_jit_compile_extraction.py` | F3,F4 | port | Compare JIT lower and compile HOST weight decisions for implicit and explicit device topology. | — | — |
| `tests/ut/runtime/test_benchmark.py` | F4 | port | Test one-time preparation for compiled and subchip entries outside timed regions. | — | — |
| `tests/ut/runtime/test_distributed_worker.py` | F4 | edit | Check before-fork preparation, one resident upload, logical rank indexing, and main’s MPI lifetime regressions. | — | Keep the MPI validation, retry, overlap and copy lifetime tests and the selected-weight preparation and resident upload cases. |
| `tests/ut/runtime/test_prebuilt_artifact.py` | F4 | port | Supply input-layout metadata in prebuilt fixtures and retain legacy artifact behavior. | — | — |
| `tests/ut/runtime/test_replay.py` | F4 | port | Check directory preparation with logical goldens, unchanged output references and both artifact paths. | — | — |

## Foundation + A5 (31)

| Path | Sections | Decision | Foundation | A5 | Main-specific resolution |
|---|---|---|---|---|---|
| `CMakeLists.txt` | F2,P1,P2,P3,P4 | edit | Register the native pass, four core source units and probe dependencies. Preserve Python-on and bindings-free builds with a single core link target in each. | Register each retained source with its owner. Omit both registry sources and the diagnostic extractor. | — |
| `docs/en/dev/passes/17-block_nz_tensor_views.md` | F1,P1 | port | Explain explicit physical NZ, logical rank five and restoration of the legacy marker. | Document load encoding, projection and target limits. | — |
| `docs/en/dev/passes/22-infer_tile_memory_space.md` | F2,P3 | port | Document the optional post-inference selection and final NZ block before backend layout resolution. | Explain placement and handoff semantics. | — |
| `docs/zh/dev/passes/17-block_nz_tensor_views.md` | F1,P1 | port | Mirror physical NZ and legacy marker documentation. | Document load encoding, projection and target limits. | — |
| `docs/zh/dev/passes/22-infer_tile_memory_space.md` | F2,P3 | port | Mirror opt-in pass placement and deferred NZ blocking. | Explain placement and handoff semantics. | — |
| `include/pypto/backend/ascend/ascend_target_spec.h` | unchanged | keep main | The temporary embedded layout spec cancels. Keep main unchanged. | Both donor deltas cancel. Preserve main. | — |
| `include/pypto/ir/transforms/auto_layout/extractor.h` | F2,P1,P2,P3,P4,P5 | edit | Declare value and operation extraction, instance and identity bindings, roots and aliases. | Declare singleton alias predicate in P1. Keep writeback bindings, producer plans and MX selection. Keep site records needed by retained probes, drop unused diagnostic surface. | — |
| `include/pypto/ir/transforms/auto_layout/model.h` | F2,P1,P2,P3,P4,P5 | edit | Import LayoutSpec, value, operation, assignment and conversion contracts plus objective evaluation. Use final fields for the locked solver. | Port analytical LoadPrice, storage, factors and all solver fields including preferred_shared_repack. Omit registry, duplicate diagnostics and test-only PlanLoad wrapper. Retain force contract for tests. | — |
| `include/pypto/ir/transforms/auto_layout/solver.h` | F2,P2 | lock | Take the final donor header directly. Skip the earlier foundation version. | Use exact donor header. Keep incompatible masks and peak reporting. | — |
| `python/bindings/modules/backend.cpp` | F3,P1 | port | Bind all three new lowering options and keep main’s capability APIs. | Export target wire names without configuring a backend. | — |
| `python/bindings/modules/passes.cpp` | F3,P1 | port | Expose preparation and AutoLayout factories, solver and loader options, expected uses, steady state and topology. | Bind backend to PassContext and preserve argument lifetime and defaults. | — |
| `python/pypto/ir/compile.py` | F3,F4,P1 | edit | Thread strategy and input policy through lower and compile, snapshot topology, bind the effective target and persist verified HOST layout decisions. | Share one compilation target and driver through lowering, dumping and codegen. | Pass the bound target and main's compile-only verification predicate. Keep the distinction between lower and compile. |
| `python/pypto/jit/decorator.py` | F3,F4,P1 | port | Forward loader policy, topology and RunConfig to JIT lower and compile. Match the specialization cache key. | Forward RunConfig backend type and execution mode on JIT lower. | — |
| `python/pypto/pypto_core/backend.pyi` | F3,P1 | port | Type the optional pass and both booleans consistently with backend bindings. | Mirror target names binding. | — |
| `python/pypto/pypto_core/passes.pyi` | F3,P1 | port | Synchronize pass factory signatures and defaults with the binding and context. | Mirror PassContext argument and documentation. | — |
| `src/backend/ascend/ascend_target_spec.cpp` | unchanged | keep main | Initializers for the old embedded extension disappear in the combined tree. Leave main unchanged. | Both donor deltas cancel. Preserve main. | — |
| `src/ir/op/tensor_ops/transform.cpp` | F1,P1 | port | Permit proven NZ-to-ND backing aliases with exact physical size and addressing, reject reorders. | Prove singleton NZ view aliases without changing physical byte order. | — |
| `src/ir/transforms/auto_layout/extractor.cpp` | F2,P1,P2,P3,P4,P5 | edit | Trace graph, reuse, call and submit edges, aliases and host storage roots. Produce compatible configurations and writer identities. | Port load decisions, pipe accounting, boundary extraction, grouped producers and MX rewrite in order. Remove only profile bookkeeping. Split pipe analysis as detailed in P2. | — |
| `src/ir/transforms/auto_layout/model.cpp` | F2,P1,P2,P3,P4,P5 | edit | Keep analytical operation, conversion, cache, packing and reuse terms and exact assignment evaluation. | Price resolved loads, adapters, stores and conversions with analytical rates. Keep evaluation parity. Omit registry wiring, TryPrice and PlanLoad. | — |
| `src/ir/transforms/auto_layout/solver.cpp` | F2,P2 | lock | Transfer final solver blob once. Preserve treewidth DP, automatic selection, repair and greedy paths. | Transplant unchanged, including factor compatibility, DP, greedy deltas, capacity repair, peak reporting and RHS lifetimes. | — |
| `src/ir/transforms/auto_layout/writer.cpp` | F2,P1,P2,P3,P4,P5 | port | Write value and argument layouts, conversions, tuple and wrapper results from the solved instance. Preserve shape, ownership and dependency edges. | Port singleton NZ metadata in P1. Materialize shared and private copies, selected source attributes, direct producer VF and Right view. Preserve scope and storage. | — |
| `src/ir/transforms/block_nz_tensor_views_pass.cpp` | F1,F2,P1 | edit | Restore legacy blocked views, preserve logically rank-five NZ, prepare internal tensors, block once and retain target-aware window proofs. | Use bound target and shared NZ window encoding when splitting wide pitches and projecting aliases. | Keep a single serialized `nz_tensor_views_blocked` contract. Review main's worker dispatch check in `src/ir/op/type_inference.cpp:2514` before changing the marker. Test legacy already-blocked IR and repeated lowering with target-specific windows. |
| `src/ir/type.cpp` | F1,P1 | port | Initialize, validate and compare blocked state wherever TensorView is reconstructed. Keep main’s type invariants. | Allow the validated FP16 RowPlusOne descriptor and enforce offset restrictions. | — |
| `tests/benchmarks/auto_layout_solver.cpp` | F2,P2,P3,P4,P5,P6 | edit | Provide the foundation probe and MessagePack reading. Use the final retained CLI across later packages. | Keep parity, writeback, peak, site listing, forcing and checks required by retained tests. Strip registry dumps and retired aliases. Preserve price-vec-to-mat-sites, explain-vec-to-mat and explain-vec-pipe. | — |
| `tests/benchmarks/export_auto_layout_input.py` | F3,P1 | port | Export a no-argument specialization immediately before AutoLayout. Check correct pass and explicit backend. | Allow explicit a5 export, preserve a2a3 default. | — |
| `tests/ut/cpp/CMakeLists.txt` | F2,P3,P4,P5 | edit | Add two assertion-enabled native tests and the opt-in solver executable. Keep main’s storage and automatic-name targets. | Register new focused tests with assertions enabled. Skip reference snapshot targets and their C++23 option. | Preserve tile storage and automatic naming targets alongside the solver, pass and probe targets. Use real core linkage and enable assertions. Keep the native alias direction specified in the plan. |
| `tests/ut/cpp/auto_layout_pass_test.cpp` | F2,P1,P2,P3,P4,P5 | edit | Port writeback, ownership, storage and property tests. Retain all foundation checks as A5 tests move. | Port semantic and pressure assertions. Separate A5 tests, rewrite shadow-dependent checks against actual prices and assignments. Omit provider-only tests. | — |
| `tests/ut/cpp/auto_layout_solver_test.cpp` | F2,P1,P2,P3,P5 | edit | Preserve objective oracle, treewidth DP and fallback coverage. Use the final load API without the test-only wrapper. | Activate RepeatedCost regression with issue pricing in P2. Keep hardware equations, exact objective, compatibility, resource and repair tests. Replace PlanLoad test calls with resolve then price. | — |
| `tests/ut/ir/transforms/test_auto_layout_storage.py` | F2,F4,P1,P2 | port | Cover weights, reuse horizon, host rank, storage aliases, lifetimes, writeback failure and capacity. | Check backing, projected weights, host/rank permissions, storage lifetimes and capacity. | — |
| `tests/ut/ir/transforms/test_auto_layout_vector.py` | F2,F3,P2,P3,P4,P5,P6 | edit | Test stores per destination, shape changes, private moves and current backing reads. | Keep parity, capacity, sharing, crossover, forced-route and emission tests. Replace registry TSV assertions with direct cost or parity observations. | — |
| `tests/ut/ir/transforms/test_block_nz_tensor_views.py` | F1,F2,P1 | port | Cover physical versus logical rank five, capability-specific loads, oversized pitch and repeat blocking. | Check packed FP4 singleton views and target-specific parent pitch. | — |

## A5 (101)

| Path | Sections | Decision | Foundation | A5 | Main-specific resolution |
|---|---|---|---|---|---|
| `docs/en/dev/backend/00-backend_handler.md` | P1 | edit | — | Describe layout extension and compile-target ownership. Exclude ISA profile API. | — |
| `docs/en/dev/codegen/a5-fp8-vec-to-cube-layout-design.md` | P7 | fold | — | Move live MX Right predicates, examples and unsupported cases into the retained cost guide. | — |
| `docs/en/dev/codegen/a5-vec-to-mat-calibration.md` | R | leave | — | Keep experimental chronology and raw protocols with the calibration branch. Cite the pinned revision. | — |
| `docs/en/dev/codegen/auto-layout-cost-simplification.md` | R | leave | — | Completed S0–S6 proposal stays with research history. | — |
| `docs/en/dev/codegen/auto-layout-implementation-plan.md` | R | leave | — | Completed package plans and unrelated opportunities stay on the reference branch. | — |
| `docs/en/dev/codegen/auto-layout-operation-costs.md` | P7 | edit | — | Condense to current objective, legal routes, analytical costs, evidence and supported probe commands. Remove historical pricing switches. | — |
| `docs/en/dev/codegen/index.md` | P7 | edit | — | Link retained cost guide only. | — |
| `docs/en/dev/language/06-register-operations.md` | P4 | port | — | Document supported physical stores and constraints. | — |
| `docs/en/dev/passes/24-resolve_backend_op_layouts.md` | P3 | port | — | Describe fallback repair for explicit AIV. | — |
| `docs/zh/dev/backend/00-backend_handler.md` | P1 | edit | — | Describe layout extension and compile-target ownership. Exclude ISA profile API. | — |
| `docs/zh/dev/codegen/a5-fp8-vec-to-cube-layout-design.md` | P7 | fold | — | Move live MX Right predicates, examples and unsupported cases into the retained cost guide. | — |
| `docs/zh/dev/codegen/a5-vec-to-mat-calibration.md` | R | leave | — | Keep experimental chronology and raw protocols with the calibration branch. Cite the pinned revision. | — |
| `docs/zh/dev/codegen/auto-layout-cost-simplification.md` | R | leave | — | Completed S0–S6 proposal stays with research history. | — |
| `docs/zh/dev/codegen/auto-layout-implementation-plan.md` | R | leave | — | Completed package plans and unrelated opportunities stay on the reference branch. | — |
| `docs/zh/dev/codegen/auto-layout-operation-costs.md` | P7 | edit | — | Condense to current objective, legal routes, analytical costs, evidence and supported probe commands. Remove historical pricing switches. | — |
| `docs/zh/dev/codegen/index.md` | P7 | edit | — | Link retained cost guide only. | — |
| `docs/zh/dev/language/06-register-operations.md` | P4 | port | — | Document supported physical stores and constraints. | — |
| `docs/zh/dev/passes/24-resolve_backend_op_layouts.md` | P3 | port | — | Describe fallback repair for explicit AIV. | — |
| `include/pypto/backend/ascend/ascend_layout_spec.h` | P1 | port | — | Separate layout extension, load encoding, target capabilities and analytical rates. Keep distinct A2/A3 and A5 defaults. | — |
| `include/pypto/backend/ascend/vec_to_mat_boundary.h` | P1 | edit | — | Keep source classification, split acceptance, partial-window proof and direct-source checks. Omit unused Protocol accessor. | — |
| `include/pypto/backend/common/operation_cost.h` | R | leave | — | Shadow query, registry, evidence and ranking API. | — |
| `include/pypto/backend/common/pto_native_ops.h` | R | leave | — | Keep base throwing lookup. Nullable lookup was for shadow queries. | — |
| `include/pypto/backend/common/vec_to_mat_handoff.h` | P1 | port | — | Carry shared handoff kinds, attributes and target contract across lowering. | — |
| `include/pypto/codegen/pto/pto_codegen.h` | P3 | edit | — | Declare source/backing validity checks, offset facts and state paired with PTOCodegen. | Keep the pimpl and function declarations. Put new state in main's `src/codegen/pto/pto_function_state.h`, an additional destination outside the donor path list. |
| `include/pypto/ir/transforms/pass_context.h` | P1 | port | — | Explicit target lifetime and inherited target binding. | — |
| `include/pypto/ir/transforms/utils/core_affinity.h` | P3 | port | — | Mark selected source at automatic Cube boundaries. | — |
| `include/pypto/ir/transforms/utils/cross_core_pipe.h` | P2 | port | — | Expose common pipe storage size and depth facts to accounting and expansion. | — |
| `include/pypto/ir/transforms/utils/l0c_footprint.h` | P1 | port | — | Share RowPlusOne byte calculation with physical allocation. | — |
| `include/pypto/ir/transforms/utils/scalar_offset_facts.h` | P1 | port | — | Declare bounded extent proof with alignment. | — |
| `mkdocs.yml` | P7 | edit | — | List only retained bilingual layout guide in English navigation. | — |
| `python/pypto/_target.py` | P1 | port | — | Resolve wire names from immutable binding table. | — |
| `python/pypto/language/parser/op_parser.py` | P3 | port | — | Round-trip attrs on both push parsing paths, including split mode. | — |
| `scripts/generate_pto_operation_costs.py` | R | leave | — | Generator for excluded ISA snapshot. | — |
| `src/backend/ascend/910/backend_910.cpp` | P1 | edit | — | Register 910 layout extension only. Skip operation profile registration and include. | — |
| `src/backend/ascend/950/backend_950.cpp` | P1 | edit | — | Register 950 layout extension only. Skip operation profile registration and include. | — |
| `src/backend/ascend/ascend_cross_core_plan.cpp` | P1 | port | — | Use one MatFifoView transformation at the boundary and in expansion. | — |
| `src/backend/ascend/ascend_layout_spec.cpp` | P1 | port | — | Land the entire target contract including boundary and MX predicates. Consumers activate in P3 and P5. | — |
| `src/backend/ascend/pto_operation_cost.cpp` | R | leave | — | ISA profile matching has no production price effect. | — |
| `src/backend/ascend/pto_operation_cost.h` | R | leave | — | No ISA registry factories. | — |
| `src/backend/ascend/pto_operation_cost_snapshot.inc` | R | leave | — | Generated calibration subset. | — |
| `src/backend/ascend/pto_ops_crosscore.cpp` | P3 | edit | — | Validate selected push and actual FIFO view, including authored split fallback. | Use main's op rules together with the handoff contract and revalidate selected sources. |
| `src/backend/ascend/pto_ops_datamove.cpp` | P3 | port | — | Check TINSERT offsets and validity, preserve explicitly synchronized cases. | — |
| `src/backend/ascend/pto_ops_shared.cpp` | R | leave | — | Base native opcode lookup suffices without the shadow provider. | — |
| `src/backend/common/operation_cost.cpp` | R | leave | — | Registry validation and dispatch serve only excluded providers. | — |
| `src/codegen/pto/pto_codegen.cpp` | P3 | edit | — | Enforce direct ND, repack and NZ source invariants at emission. Keep flag and validity history. | Add the source and backing checks through `fs_->shape` and `fs_->tile`. Preserve main's loop-backedge and descriptor definition analysis. Keep a single valid-shape update implementation, the new explicit-flag parameter, per-use bounds and reset logic. Retain upstream Cube alignment guards and check the dedicated P0 Ascend910 ND baseline. |
| `src/ir/op/reg_ops/reg_ops.cpp` | P4 | port | — | Check plain and padded FP16/BF16 stores, pitch, shape and alignment. | — |
| `src/ir/op/tile_ops/elementwise.cpp` | P3 | port | — | Keep pointwise validity metadata for tile.muls and tile.adds. | — |
| `src/ir/op/tile_ops/unary.cpp` | P3 | port | — | Keep pointwise validity metadata for tile.exp and tile.cast. | — |
| `src/ir/transforms/allocate_memory_addr_pass.cpp` | P3 | port | — | Remap values in call attributes when replacing memory references. | — |
| `src/ir/transforms/auto_layout/nz_register_producer.cpp` | P4 | port | — | Retain capability construction, coverage, dominance, alias checks, VF construction and estimates. | — |
| `src/ir/transforms/auto_layout/nz_register_producer.h` | P4 | port | — | Keep plan, writer identity, single-use requirements and ordered implementation list consumed by extraction. | — |
| `src/ir/transforms/auto_layout/operation_prices.cpp` | P2,P3 | fold | — | Move private-adapter walk, price validation and fallback functions into their runtime owners. Leave all profile queries behind. | — |
| `src/ir/transforms/auto_layout/operation_prices.h` | P2,P3 | fold | — | Move necessary helper declarations to internal vec_to_mat_cost.h or implementation-local scope. Drop OperationPriceExtraction. | — |
| `src/ir/transforms/auto_layout/vec_to_mat_cost.cpp` | P3,P5 | edit | — | Keep handoff components and MX transpose cost. Absorb fallback packing predicate and price. | — |
| `src/ir/transforms/auto_layout/vec_to_mat_cost.h` | P3,P5 | edit | — | Expose internal analytical helpers and fallback declarations only. | — |
| `src/ir/transforms/expand_mixed_kernel_pass.cpp` | P3 | edit | — | Preserve mixed protocols, actual slot shape, reservation and source revalidation. | Pass FIFO layout and source facts through `ControlFlowStmt::ForEachBody` so all bodies retain coverage. |
| `src/ir/transforms/pass_context.cpp` | P1 | port | — | Inherit and restore the bound backend across nested pass contexts. | — |
| `src/ir/transforms/resolve_backend_op_layouts_pass.cpp` | P3 | port | — | Repair explicit AIV Vec sources in assignment and evaluation forms under the target contract. | — |
| `src/ir/transforms/utils/cross_core_pipe.cpp` | P2 | port | — | Use shared ring sizing for automatic and explicit depth. | — |
| `src/ir/transforms/utils/nz_mat_load_window.h` | P1 | port | — | Derive one physical load window for pricing and emission. | — |
| `src/ir/transforms/utils/packed_fifo_sources.h` | P3 | port | — | Share canonical packed-source proofs with mixed lowering and extraction. | — |
| `src/ir/transforms/utils/scalar_offset_facts.cpp` | P1 | port | — | Implement IsProvableBoundedExtent, fail closed for unknown bounds. | — |
| `src/ir/transforms/utils/split_fifo_slots.h` | P3 | port | — | Identify joined slots consistently for both split protocols. | — |
| `src/ir/transforms/utils/vec_fifo_source_facts.h` | P3 | port | — | Retain alias and valid-shape dataflow shared by lowering, extraction and emission. | — |
| `tests/benchmarks/a5_vec_to_mat/CMakeLists.txt` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/compiler_witness.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/disasm.cmake` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/evidence_archive.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/generated_wrapper.cpp` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/host.cpp` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/kernel.cpp` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/lib_coverage.csv` | R | leave | — | Use as the external reference and offline acceptance checker. | — |
| `tests/benchmarks/a5_vec_to_mat/lib_coverage.py` | R | leave | — | Use as the external reference and offline acceptance checker. | — |
| `tests/benchmarks/a5_vec_to_mat/mtp_prefill.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/mx_right.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/onboard/CMakeLists.txt` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/onboard/emit.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/onboard/experiment.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/onboard/host.cpp` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/onboard/kernel.cpp` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/onboard/stage.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/oracle.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/producer_fit.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/producer_sweep.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/ranking.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/replay_native_rank.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/self_check.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/sim_env.sh` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/benchmarks/a5_vec_to_mat/sweep.py` | R | leave | — | Retain on calibration for reproduction. No clean build or CI dependency. | — |
| `tests/lint/check_backend_boundaries.py` | P1 | port | — | Enforce extension isolation for AscendLayoutSpec. | — |
| `tests/st/runtime/ops/test_quantized_matmul_mx.py` | P5 | port | — | Run staged MX GM fixture with both strategies and shared numerical oracle. | — |
| `tests/ut/codegen/test_mx_ops_codegen.py` | P5 | port | — | Check native FP4 detection and capability failure on selected program. | — |
| `tests/ut/codegen/test_pitched_assemble.py` | P3 | port | — | Exercise bounded dynamic BF16 partial insert. | — |
| `tests/ut/codegen/test_pto_codegen_cross_core.py` | P3 | edit | — | Reject stale selections and recheck automatic parent backing. | Preserve main's FIFO wrap, ownership and group tests and add the donor's source/backing rejection cases. Deduplicate imports. |
| `tests/ut/codegen/test_pto_codegen_ops.py` | P3 | port | — | Preserve pitch, valid-window, manual-flag and alias negative cases plus PTOAS checks. | — |
| `tests/ut/codegen/test_reg_extended_codegen.py` | P4 | edit | — | Keep direct address, per-site, affine, multi-reader and split tests. Move new layout-specific tests and local fixtures together to a dedicated module. | — |
| `tests/ut/cpp/backend_extension_test.cpp` | P1 | port | — | Keep both layout extensions and all target checks. | — |
| `tests/ut/cpp/pto_operation_cost_reference_test.cpp` | R | leave | — | No optional snapshot reference build. | — |
| `tests/ut/ir/operators/test_reg_ops.py` | P4 | port | — | Verify NZ register stores and reject invalid descriptors. | — |
| `tests/ut/ir/operators/test_tensor_view.py` | P1 | port | — | Check singleton projection and invalid layouts. | — |
| `tests/ut/ir/test_compile_pipeline.py` | P1 | port | — | Verify one target through compile, lower, dump, shared weights and legacy platform resolution. | — |
