# IR

PyPTO's intermediate representation — the contract every other layer depends on.

The IR definition is the source of truth for the whole compiler: passes are
replaceable, IR node definitions are not. Read [Overview](00-overview.md) first, then
the page covering what you are changing.

| Page | What it covers |
| ---- | -------------- |
| [Overview](00-overview.md) | The compilation pipeline from Python DSL to generated kernels, and where the IR sits in it |
| [Node Hierarchy](01-hierarchy.md) | Complete reference of every IR node type, organized by category |
| [Types and Examples](02-types.md) | The type system with practical usage examples |
| [Structural Comparison](03-structural_comparison.md) | Comparing IR nodes by structure rather than pointer identity |
| [Serialization](04-serialization.md) | MessagePack-based `.pto` serialization |
| [Operator System](05-operators.md) | Type-safe operator definitions with automatic type deduction |
| [Tensor and Tile Operators](05-tensor-tile-ops.md) | Data-operator APIs, gather forms, valid regions, and tile layouts |
| [IR Builder](06-builder.md) | Constructing IR incrementally — context managers in Python, Begin/End in C++ |
| [IR Parser](07-parser.md) | Converting Python DSL to IR via `@pl.function` / `@pl.program`, and the SSA properties it enforces |
| [Parameter Directions](08-param-directions.md) | How `In`/`Out`/`InOut` is inferred — the registry declaration every stage reads, and the four passes that build on it |
| [Multi-Output Operators](09-multi_output_ops.md) | Operators that produce several values: `TupleType` results, why destinations never become arguments, and what the registry enforces |
| [Operator Effects](10-operator-effects.md) | Functional argument access, write channels, and core placement/replication contracts |
| [Scalar SIMT IR](11-simt.md) | Void helpers, explicit launch results, scalar GM/UB access, and derived resources |
| [Single-core AutoSync architecture](53-local-autosync-architecture.md) | Operation effects, physical storage, completion demands, event planning and ownership |
| [Revision plan](54-local-autosync-revision-plan.md) | Region composition, event reuse and guard-cost acceptance gates |
| [Regional composition implementation plan](56-local-autosync-region-composition-plan.md) | Requested child capabilities, cross-provider composition and migration of physical binding |
| [Upstream integration plan](57-local-autosync-upstream-integration-plan.md) | Insert overwrite proofs, FIFO admission, tuple aliases, backend capabilities and authored credits |
| [Loop guard encoding and Qwen ownership plan](59-local-autosync-guard-and-ownership-plan.md) | Hand-written schedules, event lifetime proofs, device gates and caller obligations |
| [Intra-Block Synchronization](12-intra-block-sync.md) | AIC/AIV event synchronization within one execution block, ordering, placement, and event resources |
| [Finite Sync Demand Analysis](12-sync-demand-analysis.md) | Numerical storage generators, minimum demands, reachability and boundary contracts |
| [Logical Demand Realization](14-logical-demand-realization.md) | Retained demand to completion-token construction and independent command checks |
| [Physical Demand Realization](15-physical-demand-realization.md) | Qualified flag allocation, direct placement and independent reuse checks |
| [Runtime Valid Axes](41-general-autosync-runtime-axis.md) | Shared native geometry, actual valid metadata, placed axis aliases, reductions and direct casts |
| [Read-only External Children](41-general-autosync-readonly-child.md) | Explicit coverage, original frames and retained compact command plans |
| [Logical Synchronization](11-logical-sync.md) | SSA completion tokens, pipeline ordering, runtime address predicates, and VF completion boundaries |

## See Also

- [Passes](../passes/index.md) — the transformations that run over this IR.
- [Python IR Syntax Specification](../language/00-python_syntax.md) — the surface syntax the parser accepts.
- [IR Verifier](../passes/99-verifier.md) — the property verifiers that check IR legality between passes.

- [Autosync architecture contracts](33-sync-architecture-contracts.md) — shared logical stage, qualified descriptors, assigned plans and scalar-binding ownership.

- [Autosync branch layout](34-autosync-branch-layout.md)
- [Local AutoSync upstream integration plan for 95a44cf35](61-local-autosync-upstream-contracts-plan.md)
- [Qwen ownership under may-alias](62-local-autosync-qwen-may-alias-plan.md)
- [Local AutoSync visibility, rotating slots and A5 runtime plan](63-local-autosync-visibility-slots-runtime-plan.md)
