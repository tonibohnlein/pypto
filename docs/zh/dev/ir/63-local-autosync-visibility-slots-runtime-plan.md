# 变基到 6c8f4bed0 后的局部 AutoSync

**状态** — 第 1 项已在基于 `6c8f4bed0` 的 `ce42ec999` 落地。合并提交 `0859bda95` 集成了截至 `5f58e1073` 的 #3876 和 #3886。第 2 至 4 项已完成主机端实现和回归验证。下文保留原设计与验收标准。

## 主机端结果

- **发射器。** 在轮转 Buffer 拷贝用例上，PYPTO、DSA_RP 和 PTOAS 三种规划器在合并前后生成的 PTO 和 C++ 均完全一致。关闭 AutoSync 后与独立构建的 `5f58e1073` 比较，分支原本就复用了一次取模计算。C++ 唯一区别是注释中的 SSA 编号。复用测试覆盖失败恢复、工作区裸指针身份及经过 reshape 的物理子视图来源。
- **标量可见性。** 发现阶段与已验证操作共用缓存读取操作数的识别逻辑。原生效果分析为形参位置和写入基址建立索引。调用方分离、取任务前发布、覆盖前读者完成仍需独立证明。入口重放覆盖 24 个场景的 123,288 个调度，快照方案无错误，直接读取存储的方案有 51,660 次值不匹配。
- **槽。** 原先在 2、3、16 个槽上，直接使用有界循环变量均无法通过精确导入。解析器现在将各使用点的原生证明与原始切点的值域关联。共享和独立导入路径使用同一证据。对端槽解析保持不变。嵌套测试在兄弟循环间保留外层槽帧，并覆盖跳过一个兄弟循环的情况。内层访问 65 次和 1,025 次时，测得的导入计数一致。
- **原生向量读取。** 对 128 字节的行执行一次 256 字节的 FP32 比较时，读取会跨入下一个槽。保守规划器现在在比较完成后发出标志，并在加载相邻槽之前等待。即使两个逻辑行都能放入可用 UB，若最后一次比较的实际读取越界，直接索引和取模索引都会被拒绝。
- **运行时。** 主机端验证覆盖工作区注入后重排的 Call 和 Submit 输出、计算得到的任务 ID、录制的 Graph、启动提示、A5 驻留所有权和仅限 Tile 的排除项。独立 C 指针提供方通过隐藏写回和生成缓存测试。环境缺少 CANNBotDSL。A5 设备重载和设备性能尚未验证。
- **Qwen。** 四次运行保持了下表中的所有权、缓存 GM 访问清单、全部 132 个内核文件和 4 个编排文件。比较拒绝原因时忽略 `sync_gm_invocation.cpp` 中变化的行号。两次严格快照重放均通过，并验证了逐个移除必要拷贝的对照。

### 槽重放

每一行中直接选择与显式取模的结果均一致。`test_slot_sync_import.py` 中的用例每次访问执行一次加载、一次向量操作和一次存储。各成本元组依次列出实际执行的标志对数、屏障数、条件求值次数和额外的完成到发射关系数。必要关系取原始流水线顺序及字节冲突的传递闭包，仅保留有效载荷的完成到发射关系。所有重放均覆盖必要关系并消费全部事件。

| 槽数 | 访问次数 | 起始值, 步长 | 必要关系数 | 常规选择 | 强制保守 |
| --- | --- | --- | --- | --- | --- |
| 2 | 2 | 0, 1 | 9 | 精确 (4, 1, 4, 0) | (11, 6, 6, 3) |
| 3 | 3 | 0, 1 | 18 | 精确 (6, 1, 10, 0) | (15, 9, 0, 18) |
| 16 | 7 | 2, 2 | 84 | 精确 (14, 1, 54, 0) | (35, 21, 0, 126) |
| 16 | 1 | 5, 2 | 3 | 精确 (2, 1, 0, 0) | (3, 0, 0, 0) |
| 16 | 16 | 0, 1 | 408 | 区域前缀 (64, 1, 0, 646) | (80, 48, 0, 720) |

最后一行中当前精确绑定器请求 16 条 MTE2→V 通道，可用 ID 只有 8 个。这是所选绑定方式的限制。重放没有证明必须使用 16 个 ID。常规策略增加部分顺序约束并保留所有权。

## 基线和判定规则

本次变基引入 `95a44cf35..6c8f4bed0` 的 30 个提交。`514c18b19` 已适配工作区投影、槽跟踪和 VF 发射。第 1 项让 AutoSync 和编排代码生成共用 `OrchestrationReturnMap`。即使传参顺序为 `(table, fresh)`，返回 `(fresh, table)` 时也能将第 0 项映射回新分配的存储。任一张量分量无法确定或不同出口之间有冲突时，仍拒绝证明。通用缓冲区根收集器可保留多个可写候选项。AutoSync 只能根据已证明的存储身份判定分离。

以 `ce42ec999` 为代码基线。使用[整模型驱动](../../../../tests/ut/ir/transforms/qualify_qwen_whole_model.py)、pypto-lib `182990263ee87ef29c835ead20a716e3f4aa3d19`、PTOAS 0.80、A2/A3、40 层、batch 1、prefill 序列长度 256 重建下表。使用 `conservative_prefix`，开启标量 GM DMA，采用 may-alias，不提供不相交参数对，开启 PTOAS 插入审计。仅对快照组使用[入口值补丁](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/qwen-entry-values.patch)。 在应用快照补丁前，两份库均需应用[解码 ABI 补丁](../../../../tests/benchmarks/prefill_sync/upstream61/decode-entry-abi.patch)。使用 `--audit-cached-gm` 分别检查 prefill 的 `qk_pv_partial_plan`、`qk_pv_single_block`、`qk_pv_single_block_0` 和 decode 的 `attn_swpipe`。仅对快照组加 `--require-pypto`。

| 入口契约 | Prefill 接管数 | Decode 接管数 | 对照要求 |
| --- | --- | --- | --- |
| 普通 | 26/32 | 32/34 | 在新证明覆盖所有写入者和可观察值前，保留 8 个拒绝结果。 |
| 显式入口值 | 32/32 | 34/34 | 保留所有副本和入口语义，按下述三种对照核实下游插入行为。 |

逐叶比较规划器、归属、首个拒绝原因、内核与编排代码哈希。第 1 项的 132 个内核文件和 4 个编排文件全部一致。逐叶记录有意变化的前后证明和重放结果。分别统计编译器拒绝、委托 PTOAS 和 PyPTO 保守接管。

1. **正常编译。** 逐单元检查 `module_requested_insertion`。普通组 prefill 29/29、decode 33/33 请求插入，快照组分别为 26/29 和 32/33。只有重新接管的 4 个混合单元显式关闭插入。单元级请求不能单独说明每个叶子的同步归属。
2. **关闭插入重放。** 与正常编译的 C++ 对照，普通组分别有 26/29、32/33 一致，快照组为 29/29、33/33。
3. **严格快照重放。** 对两个快照输出分别运行 [verify_whole.py](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/verify_whole.py)，使用新的目标目录。评审已复现全部 62 条有效命令带 `--enable-insert-sync=false`，内核及编排一致。删除 prefill 的块表副本后委托 6 个叶子，删除 decode 的任一副本后委托 2 个叶子。

## 继续优化前的上游兼容性检查

**归属边界。** 主线的 `.claude/rules/pass-synchronization.md` 将普通核内同步交给 PTOAS。本分支通过默认关闭的 `PassContext.enable_pypto_autosync` 试验另一种显式方案。共享证明工具和测试应独立于该选项。禁止在选取、存储、通信或发射阶段插入普通核内同步。本分支的规划和降级仍须显式启用。改变主线同步归属需要单独决策。

**先迁移 #3886。** 在评审的两个分支尖端使用 `git merge-tree --write-tree --name-only HEAD upstream/main` 做不改变分支的比较，发现 `src/codegen/pto/pto_buffer_codegen.cpp` 和 `src/codegen/pto/pto_codegen.cpp` 有内容冲突。更新分支时按职责解决。兼容性迁移与提高分析精度分开提交。

- 采用上游 `src/codegen/pto/buffer_emitter.h` 内部的 `BufferIREmitter`。保留 `PTOCodegen` 的分派角色和作用域内激活状态、重置及错误恢复。不要恢复 `EmitCoreState::buffer_ir` 或公开头文件中已删除的 Buffer 方法。
- 将本分支的预检查和原生变体分派移到发射器的 `GenerateFunction` 和 `TryEmitCall`。变体、效果和目标判断仍由后端负责。保留工作区裸指针 ABI、逐使用点的槽归一化、reshape 后的物理子视图来源和部分选择验证。每个函数的 Buffer 状态由发射器管理。通过 `SetCurrentResultBuf` 等窄接口使用共享服务，避免直接依赖 Tile 专用状态。
- 保留委托路径较严格的槽限制。仅已验证接管的单元可使用分支扩展形式。复用代码生成器，在 Tile、委托 Buffer 和已接管 Buffer 函数间切换，包括预检查失败后生成有效函数。与新建生成器对照，检查槽、子视图、工作区状态和目标标志是否泄漏。
- 在集成后的版本重建。相同输入、规划器和目标下，关闭 AutoSync 时与上游比较，开启时与 `ce42ec999` 比较。运行 `test_partial_select_sync.py`、槽、端点工作区、寄存器辅助函数和 A5 归属测试，再运行 Qwen 矩阵。切换基线前解释每一项变化。

**将 #3876 用作边界测试。** 运行 `test_provider_jit_binding.py` 中的隐藏写回和 `GENERATED` 缓存复用测试。在支持的 A5 配置上，使用 `tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py` 中的 `test_cannbotdsl_jit_persistent_ready_reuse` 验证 `BINARY_READY` 重载。已就绪的外部二进制不提供新的原生效果或事件占用证据。外部声明歧义及未知写范围仍作拒绝对照。

## 第 2 项 — 标量 GM 可见性

### 2A. 明确当前流水线的证明范围

上游 #3811 在 `src/ir/transforms/insert_comm_fence_pass.cpp` 中，对既有缓存读又有绕缓存写的 Functional 阶段 InCore 函数运行 `VerifyScalarStaleReads`。它能看到最终通信标记。`scalar_stale_read.cpp` 中的 `KernelFacts::Location` 和状态转换识别已知地址历史。地址未知时可能没有诊断。通过检查不能证明两个外部参数不相交。

核实 `src/backend/ascend/ascend_lowering_passes.cpp` 和 `python/pypto/ir/pass_manager.py` 中的顺序。选取和可选的 AIV 标量 DMA 暂存先于 `InsertCommFence`。诊断后运行 `LowerTileToBuffer`，仅在显式启用时追加 `RealizeSync`。`utils/buffer_scalar_staging.cpp` 仅暂存符合条件且无附加标注的操作。分别开关 DMA 和 AutoSync，检查各阶段实际收到的操作。当前 A5 绕缓存写没有 Buffer 降级规则，应验证保留 Functional 或对应的诊断。

1. 在 `tests/ut/ir/transforms/test_scalar_stale_read.py` 中分别开关 AutoSync，走默认流水线。记录首个失败的 pass 和三个源码位置。确保前序变换不会让已知的陈旧读内核获得接管。单独记录目标不支持的诊断。
2. 有合法降级路径时，在 Buffer IR 上重复测试。在 `test_ordinary_cached_gm_read.py` 中覆盖融合、分阶段以及跳过 `InsertCommFence` 的直接 Buffer IR。在 `test_reg_bundle.py` 中保留独立的 A5 绕缓存辅助函数对照。
3. 记录选取时的访问类型、实际降级指令、所需证明和最终归属。区分 AIV 上经 MTE2 暂存后本地读、保留指针的 `buffer.gm_read` 和 A5 的 `buffer.gm_read_bypass`。

| 示例 | 预期结果 |
| --- | --- |
| 缓存读 `a[i]`、绕缓存写 `a[i]`、fence、再次缓存读 | 保留上游陈旧读诊断。流水线屏障无法修复陈旧缓存行。 |
| 再次读取前插入覆盖该地址的失效操作和 fence | 此处局部诊断消失。仍须证明放置、顺序以及原生契约。 |
| 失效地址无关、某分支跳过失效、循环回边再次访问 | 覆盖危险路径。保留已证明冲突的上游诊断，未解决的危险禁止接管。 |
| `while` 条件在绕缓存写后再次读同一地址 | 检查 `flatten_call_expr_pass.cpp` 保留初始读及之后每次条件测试的读。只读一次会改变语义。 |
| 两个 `split_aiv` 块访问同一位置 | 复用 `test_expand_mixed_kernel_a5.py`。分别检查同通道陈旧读和不同通道历史。不同通道无诊断不能证明通道间顺序。 |
| 带 `comm_acquire` 的失效操作或不同的相邻基址 | 可能被消除的标记及仅形状相同的范围不能清除陈旧历史。用全缓存和相同基址失效作为正例。 |
| 两个可能重叠的外部描述符 | 即便局部检查无报错，也要保留别名证明义务。 |
| 生产者、缓存读取者、下次覆盖 | 分别删除发布、任务取用前排序以及读取结束的保证。除非已证明分离，否则任一缺失均阻止接管。 |

### 2B. 共享分类并保留独立证明

目前 `OrdinaryGmUses` 和 `GmAliasPartition::CertifiesCachedRead` 按操作名判断，`NativeGmEffects` 和分派摘要读取 `RequiresReadOnlyGM()`。在 `src/ir/transforms/utils/sync_gm_invocation.cpp` 和 `src/backend/ascend/buffer_sync_contract.cpp` 中统一这些判断。先对所有支持的标量变体做一致性测试。优先复用已有原生效果查询。仅在两个合法变体的证明义务有区别时引入类型区分。

- 降级前复用 `op_predicates::IsDCacheBypassRead/Write`。在 `select_buffer_ir_functions_pass.cpp` 和 `lower_tile_to_buffer_pass.cpp` 保留访问策略。禁止由标量结果类型推断绕缓存契约。
- 共享访问分类和操作数身份。在 `physical_sync_allocation.cpp` 的 `CheckCachedGmRead` 和原生资源收集、`closed_prefix_sync.cpp`（含无令牌归属）、`conservative_sync_dataflow.cpp`、`peer_local_effects.cpp`、精确导入和调用审计中验证一致性。保留未知隐式写和不支持的调用。不要跨上下文按调用指针缓存完整的原生操作。发现阶段不具备 `SyncFootprintResolver::QualifyPayload` 要检查的目标、底层存储和放置证据。
- 若修改 `NativeGmEffects`，预先索引形参位置及写入存储身份，用等价的集合查询取代重复线性搜索和标量读写笛卡尔积。可能别名仍须有界的调用方证明。以小规模穷举为参考，测试独立形参和共享别名数量增长时的行为。
- 局部历史诊断保留在上游。不要在 AutoSync 复制地址遍历器或给函数附加检查成功标志。若 2A 发现遗漏诊断，在首次改变或丢失访问的位置修复。
- 仅在 A2/A3 TensorMap 下由 `sync_task_occurrence.cpp` 证明任务顺序。提前解析可能保证执行顺序，却使缓存读任务过早取用。单独检查覆盖前读结束。在 A5 或 HostBuildGraph (HBG) 下，不得套用此证明。同次分派冲突须有分离、协议证明或显式入口值保证。

下列判定针对可能重叠的缓存读，每个谓词均覆盖相关动态实例。

```text
for each possible conflicting writer:
    if proved_disjoint_or_mutually_exclusive: continue
    if same_dispatch: require a certified local or peer ordering and visibility proof
    if writer_can_precede: require publication before reader pickup
    if reader_can_precede: require reader completion before overwrite
```

**第 2 项验收** — 诊断矩阵和[入口重放](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/replay_entry.py)通过，删边对照均拒绝，各写入者的证明结果与基线一致。运行普通及混合端点缓存读、部分注意力表、入口值、陈旧读和寄存器辅助函数测试。若分类已一致且只缺覆盖，仅提交测试。本项无接管率增长要求。

## 第 3 项 — 嵌套区域中的轮转槽

### 3A. 固定原生表示

上游 #3814 在 `include/pypto/ir/transforms/utils/` 下提供了 `CanonicalSlotCollector`、`BufferLoopSlotUses` 和 `multi_buffer_geometry.h`。选取和 PTO 发射已使用它们。`src/codegen/pto/pto_buffer_codegen.cpp` 对委托函数施加更严格的同时存活槽选择约束。PyPTO 接管的函数允许独立证明的选择器。保留两套准入规则。

在 `test_slot_index_normalization.py` 和 `test_slot_sync_import.py` 比较三个用例。本分支从 Tile 降级的输入、直接构造的 `slot(ring, i)` Buffer 函数和等价的显式取模。对 Buffer 输入进行序列化往返。逐使用点记录环、基址、物理跨度、原始循环、原始及生效选择器、槽号和字节窗口。对照原生表示与独立的小规模执行。仅区域名称不同不能证明分离。

### 3B. 在精确和保守分析中消费已验证的槽选择

本分支的 `lower_tile_to_buffer_pass.cpp` 创建句柄时已使用 `canonical_slots_.normalized_indices`。上游 #3814 能证明有界的直接循环变量，无须额外取模。原始 Buffer 输入可跳过本分支的 Tile 改写。检查 `placed_sync_import.cpp` 的 `SlotCoordinates` 及 `sync_footprint_resolver.cpp` 的范围包络和模槽信息。仅当 3A 证明路由、精度或发射存在差异时才改写。若三者一致，仅保留回归测试。

```text
ring = alloc_multi(2, base=4096, slot_bytes=512)
for i in range(0, 2):
    tile = slot(ring, i)         # 此处等价于 slot(ring, i % 2)
    load(gm[row=i], tile)        # 保留原始 GM 坐标
```

整槽访问的两个物理窗口为 `[4096,4608)` 和 `[4608,5120)`。第三次直接索引越界，第三次取模则返回槽零并须等待最后一个读取者。

1. 在 `SyncRegionImport` 中复用现有的逐目标证明。保留对原始赋值和操作数的 `LookupAtCut` 查询，另行推导归一化槽坐标。合成表达式在原位置没有已记录的范围。保留作用域和验证检查，在克隆或重载后重新计算，禁止全局替换数据计算中的循环变量。
2. 在 `sync_footprint_resolver.cpp` 和 `placed_sync_import.cpp` 由同一个已验证表达式求首槽和步幅。用扩宽算术验证偏移、跨度和最后一次递增，检查含填充的物理跨度。保留 `QualifySlot` 的循环和作用域检查，以及独立证明的 AutoSync 扩展形式。
3. 通过 `sync_region_boundary.cpp` 和 `composed_sync_region.cpp` 传递槽信息。保留外层访问键、跳过分支、兄弟循环重置和回边。仅证明范围时使用包络。放置未知不能证明完全覆盖或释放事件。`peer_local_effects.cpp` 获得同等证据前保留混合端点限制。
4. 仅对已迁移形式删除重复的选择器解码。区分重复读取者的阶段预算和原生槽数上限。不要靠增大求解器预算通过准入测试。

**第 3 项验收** — 独立执行以下对照。

- 测试单槽普通分配、2/3/16 槽环、部分轨道、非互素步幅、空循环、兄弟循环和跳过的内层读。拒绝窄化、负索引、模数不符、外来循环变量和最终递增溢出。保留其他已证明的选择器回退行为。
- 小用例独立重放原始地址和所有必要的完成到发射顺序，包含同槽两个读取者。确保同槽等待，精确路径上可用的另一槽不受阻。验证回边事件消费和复用，分别报告执行的标志、屏障、守卫和多余顺序。
- 在 `test_slot_sync_import.py`、`test_regional_slot_composition.py`、`test_streamed_slot_composition.py` 和 `test_peer_loop_slot_order.py` 覆盖仅精确、强制保守和普通选择。在 `test_lower_tile_to_buffer_slots.py` 覆盖委托发射。固定形状比较 65 和 1,025 次访问，检查导入不展开循环。包含一例使用同组指令但结构不同的嵌套循环。

## 第 4 项 — A5 运行时边界和原生效果

### 4A. 保留启动和完成语义

本组回归可以独立于 3B 开始。利用 #3836、#3848 和 #3865 测试计算得到的任务 ID、延迟完成的等待者和阶段锚点。从 `inline_functions_pass.cpp` 经 `orchestration_task_dispatch.cpp` 到 `sync_task_occurrence.cpp` 核对实际启动 ABI。保留 `token_sync.cpp` 中托管表改写的 TensorMap 限制。

| 输入 | 需要检查的证据 | 反例 |
| --- | --- | --- |
| 辅助函数两次使用一个计算得到的任务 ID | 只计算一次生产者表达式，两处均依赖同一次提交，序列化后保持不变。 | 删除一条可达分支上的依赖。对应顺序必须保持未证明。 |
| 含远程信号的 HBG 启动 | 检查 `(may_defer, phase_anchor)`。独立工作为 `(0,0)`。通知、普通等待、带端点同步的托管 AIV 集合通信和 CCU allgather 为 `(0,1)`。使用 `defer_wait` 且标记为延迟完成的等待者为 `(1,1)`。检查 SPMD 和混合启动的并集，以及记录的 Graph。 | TensorMap 不发射这两个 HBG 提示。两者均不能证明 GM 发布、任务取用顺序或独立兄弟任务间的依赖。 |
| A5 混合共享 L1 端点对 | 比较原始及降级后的跨核操作、通道顺序、显式排空和两端归属。 | 不支持的端点或资源冲突禁止局部发布。分开处理 EVENT、BUFID 和手动信用资源域。 |

使用 `test_inline_functions.py`、`test_orchestration_task_deps.py`、`test_orchestration_codegen_graph.py`、`test_a5_sync_ownership_target.py` 和 `test_resident_mat_codegen.py`。在支持时检查两种运行时。保留通信栅栏和跨核顺序。任何协议变更均需另行设计。 单独验证 A2/A3 TensorMap 顺序。A5/HBG 只检查发射和拒绝。两个独立标志以[启动 ABI](../codegen/01-orchestration_codegen.md)为准。

### 4B. 固定原生排除项和未来接管的边界

下列现有上游用例属于回归对照，保留当前路径。若要扩大范围，在修改求解器或归属前先证明存在可达的 Buffer 形式，单独评审全部效果和资源占用。

| 对照 | 已有行为和测试 | 后续边界 |
| --- | --- | --- |
| 填充单元素 TLOAD (#3837) | 复用 `test_pto_codegen.py` 的 INT32 加载和 fillpad 用例。`src/backend/ascend/pto_ops_memory.cpp` 中的 `UseSingletonTransferView` 只调整传输视图。保留使用者布局。该场景超出全有效 FP32 A5 DMA 试点范围。 | 保持委托。后续 Buffer 提案必须覆盖 ND 与 DN、空加载与单元素加载、fillpad 和邻近写入，含原生取整字节。 |
| 二元列求和 (#3810) | `src/backend/ascend/pto_ops_elementwise.cpp` 注册分配别名规则，禁止目标复用临时操作数 1。`src/backend/ascend/buffer_axis_recipes.cpp` 的 `SupportsLogicalBufferAxis` 将二输入形式保留在 Tile。 | 在 PYPTO 和 DSA_RP 下运行 `test_memory_reuse.py` 的 `test_a5_binary_col_sum_output_is_disjoint_from_scratch`，覆盖 63 和 64 行 × 192 列。验证保留 Tile 和存储分离。不要为非法重叠添加临时区规则或屏障。 |
| 标量绕缓存辅助函数 | 保留[现有试点限制](61-local-autosync-upstream-contracts-plan.md)。2B 和 4A 后复查辅助函数身份、资源占用和运行时绑定。 | 验证原生调用者与辅助函数链接、控制寄存器保持、生产者值可见以及覆盖前读结束。逐条删除依赖。获得 A5 证据前保持委托。 |

**第 4 项验收** — 运行时矩阵、发射代码、重放和拒绝对照通过后，可接受主机端兼容性改动。每项新增接管均需单独变更，验证目标效果、原生资源及设备正确性。设备任务说明和包保存在仓库外。

## 其他上游变更的处理

| 上游变更 | 使用方式 |
| --- | --- |
| #3838、#3849、#3853、#3868、#3872 | 用公开流水线的 Call 和 Submit 补充第 1 项。投影带注入工作区或隐藏集合通信写回的重排输出，使用提交所得任务 ID，同时核对发射参数及 GM 根。缺失或冲突的映射保持未证明。 |
| #3751、#3850 | 运行 `test_materialize_async_sessions.py`。两次传输可共享会话，但保留各自事件及完成模式。改变集合通信的运行时核数，禁止由核数推断局部完成。 |
| #3821、#3823、#3834、#3827 | 复用 `python/pypto/torch/interop.py` 和 Torch 互操作及启动测试，检查视图偏移、注册生命周期和运行时对齐。注册的存储句柄不能证明无别名。在支持的路径中入队前检查同一存储上的分离和重叠视图。 |
| #3812、#3832、#3842、#3867、#3871、#3835 | 分别跟踪 Tile 和寄存器输入的 `pl.select`。保留 VMI、VF 和 SIMT 各自的发射职责。寄存器谓词或提高的 VPTO 布局上限不提供 Buffer 操作契约。 |
| #3813、#3817、#3779、#3841、#3851、#3874 | 适用时复用上游测试运行器和用例。这些提交无须修改规划器或 CI。 |

## 落地顺序

先迁移 #3886 并检查 #3876 的输出一致性。随后做 2A 和 3A。仅在确有不一致或重复时实施 2B，仅在测得精度损失时实施 3B。4A 和 4B 保持为独立兼容性测试。每项变更使用反例和四组基线评审。在同一构建上运行后端边界检查、CTest 和相关 Python 套件。保持公开 API 和默认值不变。若发射调度发生变化，先比较顺序和实际执行的同步开销，再决定是否需要设备计时。输出不变时无须启动新一轮计时。
