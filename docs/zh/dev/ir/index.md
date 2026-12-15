# IR

PyPTO 的中间表示 —— 其他所有层都依赖的契约。

IR 定义是整个编译器的真源：pass 可以重写，IR 节点定义不可以。先读[概览](00-overview.md)，
再读与你所改动内容对应的页面。

| 页面 | 内容 |
| ---- | ---- |
| [概览](00-overview.md) | 从 Python DSL 到生成 kernel 的编译流水，以及 IR 在其中的位置 |
| [节点层次](01-hierarchy.md) | 所有 IR 节点类型的完整参考，按类别组织 |
| [类型与示例](02-types.md) | 类型系统及其实际用法示例 |
| [结构化比较](03-structural_comparison.md) | 按结构而非指针身份比较 IR 节点 |
| [序列化](04-serialization.md) | 基于 MessagePack 的 `.pto` 序列化 |
| [算子系统](05-operators.md) | 带自动类型推导的类型安全算子定义 |
| [Tensor 与 Tile 算子](05-tensor-tile-ops.md) | 数据算子 API、gather 形式、有效区域与 Tile 布局 |
| [IR Builder](06-builder.md) | 增量构造 IR —— Python 用上下文管理器，C++ 用 Begin/End |
| [IR Parser](07-parser.md) | 通过 `@pl.function` / `@pl.program` 把 Python DSL 转成 IR，以及它强制的 SSA 性质 |
| [参数方向](08-param-directions.md) | `In`/`Out`/`InOut` 如何被推导——各阶段共同读取的注册表声明，以及基于它的四个 pass |
| [多输出算子](09-multi_output_ops.md) | 产生多个值的算子：`TupleType` 结果、为什么目的地绝不作为参数，以及注册表强制的规则 |
| [算子效应](10-operator-effects.md) | Functional 参数访问、写通道及核放置/复制契约 |
| [标量 SIMT IR](11-simt.md) | 无返回值 helper、显式 launch 输出、GM/UB 标量访问及自动资源推导 |
| [单核 AutoSync 架构](53-local-autosync-architecture.md) | 操作效应、物理存储、完成需求、事件规划及所有权 |
| [修订计划](54-local-autosync-revision-plan.md) | 区域组合、事件复用和守卫成本的验收步骤 |
| [区域组合实施计划](56-local-autosync-region-composition-plan.md) | 按需请求子区域能力、组合不同分析结果以及迁移物理绑定 |
| [上游契约集成计划](57-local-autosync-upstream-integration-plan.md) | 插入覆盖证明、FIFO 准入、元组别名、后端能力和手工信用资源 |
| [循环条件编码与 Qwen 所有权计划](59-local-autosync-guard-and-ownership-plan.md) | 手工调度、事件生命周期、设备验证与调用方义务 |
| [块内跨核同步（intra-block synchronization）](12-intra-block-sync.md) | 同一执行块内 AIC/AIV 的事件同步、流水线顺序、核归属及事件资源 |
| [有限同步需求分析](12-sync-demand-analysis.md) | 数值存储生成边、最小需求、可达性与边界契约 |
| [逻辑需求实现](14-logical-demand-realization.md) | 保留需求到完成 token 的构造与独立命令验证 |
| [物理需求实现](15-physical-demand-realization.md) | 限定范围内的标志分配、直接放置及独立复用检查 |
| [运行时有效轴](41-general-autosync-runtime-axis.md) | 共享物理几何、实际有效元数据、放置轴别名、归约和直接转换 |
| [只读外部子区域](41-general-autosync-readonly-child.md) | 明确覆盖、原始坐标和保留紧凑命令计划 |
| [逻辑同步](11-logical-sync.md) | SSA 完成凭证、流水顺序、运行时地址谓词与 VF 完成边界 |

## 另请参阅

- [Passes](../passes/index.md) —— 运行在该 IR 之上的各种变换。
- [Python IR 语法规范](../language/00-python_syntax.md) —— parser 接受的表层语法。
- [IR 验证器](../passes/99-verifier.md) —— 在 pass 之间检查 IR 合法性的属性验证器。

- [自动同步架构契约](33-sync-architecture-contracts.md) —— 共享逻辑阶段、已限定描述符、分配方案和标量绑定所有权。

- [Autosync branch layout](34-autosync-branch-layout.md)
- [面向 95a44cf35 的局部 AutoSync 上游集成计划](61-local-autosync-upstream-contracts-plan.md)
- [Qwen 在 may-alias 模式下的所有权计划](62-local-autosync-qwen-may-alias-plan.md)
- [局部 AutoSync 可见性、轮转槽和 A5 运行时计划](63-local-autosync-visibility-slots-runtime-plan.md)
