# DSA-RP 的操作与存储访问

**设计提案。** 当前[分配器](47-allocate_memory_addr.md)能识别整块分配之间的交接。
建议识别器进一步回答一个问题。

**如果两个允许复用的分配对象共享字节，哪些原本可以重叠执行的操作可能需要相互等待？**

## 从执行顺序的变化出发

假设两个 Vec 缓冲区 A 和 C 的逻辑生命周期不重叠。向量流水线读取 A 时，
DMA 引擎本可开始填充 C。此例中，向量读取与 DMA 填充都覆盖各自的整块分配。

```text
A = load(x)
B = cast(A)           // final vector read of A
C = load(y, row)      // first DMA write of C
use(B, C)
```

| 情形 | A 和 C 共享存储的影响 |
| --- | --- |
| 加载独立，字节重叠 | 重新填充必须等待读取完成。新增读后写（WAR）风险。 |
| 加载独立，字节不重叠 | 两次访问没有冲突。 |
| 两次调用之间存在保证完成的全流水线屏障 | 所需的顺序已经成立。 |
| `row` 依赖从刚写入 B 的值中读取的标量 | 如果该依赖能证明完成，加载本来就需要等待。 |
| `row` 来自无关的 tile | 仅凭这一依赖仍然无法排除原有风险。 |

依赖和屏障对照用例来自生产参考版本（`a4bbcf94`）的
`tests/ut/ir/transforms/test_dsa_execution.py` 中的 `test_vector_read_before_refill`。
相同的访问描述可能产生不同的判断。新增的顺序约束可能减少流水线重叠。
实际停顿及其持续时间取决于调度与时序。同步仍由 PTOAS 负责。

## 两个查询，一种访问记录

在 `5d2ba7a5` 的 `src/ir/transforms/dsa/reuse_penalty_recognizer.cpp` 中，
收集器先查找分配区间，跳过没有映射操作数的调用，因而丢失 GM 和影响顺序的位置信息。
新的 `CollectOperationSites` 先描述各静态位置，再查找区间。
整缓冲区识别器将这些记录映射到已知的分配对象。私有测试接口中的物理访问查询使用相同的记录。
惩罚选择仍沿用整缓冲区检查。以下草案说明两个查询如何配合。

```cpp
auto sites = CollectOperationSites(func, backend);
const auto root_extents = IndexAllocationExtents(plan);
FootprintAnalysis footprints(backend, func, sites, root_extents);

// One slot of this site, under facts supplied for this visit
const auto& site = sites[site_index];
auto access = footprints.Describe(site, site.effects.slots[slot_index], direction, visit);
```

### 1. 操作访问了哪些操作数？

**按照选定的降低方式，这个操作消费或修改哪些数据，在哪个执行资源上运行？**
每个静态位置回答一次。输入包括实际调用的参数、属性和结果绑定、当前后端及函数选定的降低方式。
无需提供分配对、放置、循环迭代或前驱状态。

#### 最少需要回答的问题

| 问题 | 调用方需要的信息 |
| --- | --- |
| 哪一次使用？ | 此位置的参数索引或结果槽位，包括元组字段。即使存储相同，`tile.add(x, x)` 的两次使用也要保留。 |
| 扮演什么角色？ | 区分实际数据、工作区和仅用于描述符的操作数。保留对原始 IR 中标量输入、索引、形状和条件的引用。 |
| 对数据做什么？ | 读、写、读写、无数据访问或未知。必要时保留效应的条件。写入本身无法说明覆盖了多少字节。 |
| 结果指向什么？ | 区分计算结果、声明、视图及绑定到参数的结果。绑定更新只计一次。 |
| 如何执行？ | 已知时保留准确的发射流水线。即使未涉及参与放置的缓冲区，也要保留显式等待及其作用范围。仅凭流水线无法证明只发射一条硬件指令，也无法证明完成。 |

#### 每个静态位置只查询一次

`src/ir/transforms/dsa/execution_control.cpp` 中的 `WalkExecutionControl` 按词法顺序为调用和异步提交
编号，包括不可达代码。它可以在一次遍历中构建控制流图并报告各个位置。
`BuildExecutionControl` 可以在没有后端的情况下单独构图。
`operation_effects.cpp` 在遍历结束后解析元组字段，并使用原始操作和可选的 SSA 结果描述每个位置。
绑定到参数的结果字段也保留自身绑定和参数索引，
用于查询。该字段的读写方向均为 `Never`，更新由其对应参数记录。
`operation_effects.h` 中的 `SlotEffects` 按位置标识参数或结果字段，保留其角色、绑定及读写方向。
`OperationEffects` 记录槽位、可选的流水线、顺序、可能存在的未列出效应及原始注册表证据。
标量、属性、视图来源和同步操作数仍可从原始 IR 获取。

每个方向有四种可能的状态。`Never` 排除该方向。`Always` 表示只要调用执行，
选定的契约就规定该方向的效应。`If(expr, sense)` 引用现有 IR 条件以及触发该效应的真假值。
`Unknown` 表示该方向尚未确定。读写两个方向默认为 `Unknown`。
仅凭这些状态无法确定字节范围非空，也无法确定完成时间。

对于 `out = tile.matmul_acc(acc, lhs, rhs, p)`，查询返回以下信息。

| 槽位 | 角色 | 读 | 写 |
| --- | --- | --- | --- |
| 参数 0，acc | 实际数据 | `If(p, false)` | `Always` |
| 参数 1，lhs | 实际数据 | `Always` | `Never` |
| 参数 2，rhs | 实际数据 | `Always` | `Never` |

结果指向参数 0，无需重复记录写入。将 `p` 绑定为真只会消除对累加器旧值的读取。
覆盖范围查询使用的访问标识由静态位置、槽位和一个方向组成。按需从槽位生成对应访问，
避免额外存储一份读写列表。

例如，考虑之前对另一个缓冲区的写入，该缓冲区可能与累加器共享字节。
初始化可以排除读取累加器旧值引起的写后读冲突，但仍可能存在写后写冲突。
是否会新增等待仍取决于字节重叠和已有的顺序关系。

`may_have_unlisted_effects` 表示已列出槽位之外可能存在的效应，包括隐藏的运行时状态和
通过函数参数传入的存储。即使该标志为假，已列出的槽位仍可有 `Unknown` 方向。
例如，宽行 `tile.row_sum` 有显式临时空间槽位，其使用情况尚未确定。
标志为假且列表为空时可以确认没有数据访问。不透明调用和未建模的 `Submit` 保持该标志为真。
流水线未知时仍保留已知事实。

执行分析需要分别确定哪次发射启动每次访问、消费者何时可用各个结果、
各个操作数的存储何时可复用。例如，`tile.addc` 分两步降低，进位读取较晚。
即使两步完成时间不同，输入方向仍然已知。SSA 使用关系标识值的来源。
只有已证明的依赖才能据此推导等待，且等待仅涵盖保证在此次使用前完成的效应。

`Ordering` 独立于数据效应。已知的普通位置使用 `None`，已识别的显式顺序操作使用
`Explicit` 并从原调用获取作用范围，顺序未确定时使用 `Unknown`。
识别器不能跨越顺序未确定的位置推断操作相互独立。

对于异步分布式传输，会话槽位描述可变的队列状态。读写作用于句柄，不表示存储字节。
原操作保留会话和事件表达式。显式临时 tile 由独立的工作区槽位描述。
在协议确定释放时机之前，传输的顺序保持未知。对于标志操作，原调用保留核心、
流水线和静态或动态事件 ID。收集器不对信号和等待进行配对。

六个分布式传输操作都可能存在未列出的效应。对端视图可能读取通信上下文。
在 Ascend950 上，PUT 还可能通过隐藏的 GM 参数 `__urma_scatter_scratch` 写入描述符。
该存储在调用中没有槽位。收集器保留显式操作数的方向和绑定，顺序为 `Unknown`。
`pld.system.make_session` 可能读取不透明的上下文，顺序未确定。
阻塞式 `pld.system.wait_event` 可能轮询完成队列，并显式约束调用方的顺序。
这两个操作都可能存在未列出的效应。`pld.system.defer_wait_event` 将完成责任交给任务，
其本地顺序保持未知。

操作查询不计算字节范围。对于 `tile.extract`，识别源读、目标写和可能存在的缩放操作数。
在调用上保留行、列和形状表达式，供覆盖范围查询使用。行索引动态时，
即使源字节范围未知，仍可以知道目标会被写入。[识别器](dsa-rp-recognition-principles.md)
负责判断哪些迭代实际执行、哪些访问已经完成以及共享是否会引入等待。

#### PyPTO 已提供的能力

复用[算子效应](../ir/10-operator-effects.md)和现有别名工具。
在重新设计的基线中，以下契约分别回答上述问题的一部分。

| 现有来源 | 用途和限制 |
| --- | --- |
| `include/pypto/ir/op_registry.h` 中的 `OpRegistryEntry::GetExecutionMemoryAccessEvidence()` | `NoAccess` 涵盖声明和零拷贝视图。`Functional` 给出通常的 tile 参数读和结果写，同时要考虑显式参数效应和结果绑定。`Unknown` 需要补充证据。这些分类都无法证明字节覆盖范围。 |
| `GetArgEffect(i, kwargs)` 和 `HasDeclaredArgEffect(i)` | 使用实际关键字参数，区分默认值和声明。仅凭默认的 `Read` 无法区分消费实际数据的 tile 和形状描述符。 |
| `src/ir/transforms/utils/` 中的 `ResultAliasedArgIndex`、`TupleResultAliasOperands` 和 `IsBufferAliasingViewOp` | 复用已声明的结果绑定和视图关系。保留 IR 中已有的语义别名。仅与输入共享内存空间无法证明绑定。 |
| `IsWorkspaceArg`、`GetLaneInvariantArgKind` 和 `Backend::PlanOpScratch` | 分别描述已声明的工作区、切分语义和编译器临时空间规划。依据选定的降低方式判断是否实际使用临时空间及其访问方向。 |
| `src/backend/common/backend.cpp` 中的 `Backend::TryInferPipe` | 已注册的 `f_infer_pipe` 回调返回可选的准确流水线。回调返回 `nullopt` 时保留未知结果。只有未注册回调的调用才会进入通用 PTO 规则。单独的 `InferPipe` 查询可能回退到推测值。 |
| `GetBufferArgEffect` 和 `GetBufferResultSpec` | Buffer IR 已区分数据与元数据并记录结果归属。Ascend 流水线中的 `AllocateMemoryAddr` 位于函数选择之后和 [LowerTileToBuffer](59-lower_tile_to_buffer.md) 之前。分析 Tile IR 时使用选定的降低方案。Buffer 操作数索引可能不同。 |

#### 哪些调用需要细化

简单情况按常规注册表契约处理。只有当现有契约无法表达必要区别时才添加针对性规则。
依赖目标的判断放在后端或相应的降低方案中。避免在识别器内另建算子注册表。

| 调用 | 已有证据 | 所需局部结论 |
| --- | --- | --- |
| `tile.add(a, b)` | `Functional`，两个参数均为默认读 | 读两个 tile 并写结果。函数式声明为默认值提供依据。 |
| `tile.create` 和零拷贝 `tile.slice` | 均为 `NoAccess` | 前者声明存储，后者保留源视图。两者都不初始化实际数据。 |
| `tile.col_expand(target, col)` | 两个参数均默认为 `Read`。Ascend Tile 代码生成使用操作数 1。 | 用 target 获取形状，读 col 并写结果。即使 col 是 target 的视图，也保留对 col 的读。 |
| `tile.row_sum(x, tmp)` | 参数 0 声明读。参数 1 标记为切分时保持不变的临时空间。 | 读 x 并写结果。有依据时报告实际临时空间效应，已证明未使用时报告无访问，否则将 tmp 标为未知。 |
| `tile.tmov_x2zz(src, tmp)` | `Functional`，参数 1 显式声明 `Write` | 在受支持的目标上读 src，写 tmp 和结果。工作区并不一定被读。 |
| `tile.store(src, offsets, dst)` | 参数 2 的效应取决于关键字参数，结果指向参数 2。 | 读 src，写 GM 目标一次。原子更新还读 dst。保留偏移用于覆盖范围查询。 |
| `tile.matmul_acc(acc, lhs, rhs, init_cond)` | 参数 0 声明 `ReadWrite`，结果复用它。 | 读 lhs 和 rhs。写 acc 一次。仅在不执行初始化时读旧的 acc。 |

最后一行需要考虑选定的降低方式如何表示累加器更新。在 Ascend Tile 路径中，
`src/backend/ascend/pto_ops_elementwise.cpp` 选择初始化或累加指令。
若 `init_cond` 缺失或为假，报告读取旧的 acc。若为真，则省略该读。
对于运行时条件，保留原条件以及触发读取的真假值。查询无需知道哪次迭代是第一次。
在 Buffer IR 中，`buffer.matmul` 和 `buffer.matmul_acc` 的目标参数 2 分别为写和读写。
`tile.matmul_acc` 绑定的目标是参数 0。

#### 五个实施步骤

以下步骤说明操作收集器如何从原有的整缓冲区识别器中拆出。原收集器的源码行号对应
`5d2ba7a5`。现有收集器在细化效应的同时保留操作的注册表依据，
使现有识别器仍能要求完整窗口证明。仅凭已知角色或方向无法确定一个操作可以引入惩罚。

在 `src/ir/transforms/dsa/` 中保留一个仅供本 pass 使用的查询，收集器在每个静态位置调用一次。
使用 `allocate_memory_addr_pass.cpp:536` 已有的 `BufferIRFunctionScope`，
为每个函数确定一次实际降低路径。测试与正常分配使用相同的选择。此时两条路径仍包含 Tile IR。

| 步骤 | 改动 | 验收检查 |
| --- | --- | --- |
| 1. 收集通用效应 | 从 `reuse_penalty_recognizer.cpp:335` 的 `RecordCall` 中拆出静态位置收集。在查找分配区间之前描述调用。保留 `NoAccess` 位置。仅对普通数据槽位使用 `Functional` 默认规则。保留尚未解析的位置。 | `add(x, x)` 有两个源槽位。`create` 和 `slice` 不写实际数据。即使没有 DSA 区间也保留 GM 操作数。 |
| 2. 确定角色 | 先检查实际签名和显式参数效应，再应用函数式默认规则。统一声明的 `no_arg_writes()` 无法证明参数消费数据。 | 对相同操作数比较 `col_expand` 和 `col_expand_add`。只有后者读取第一个 tile。检查 `tmov_x2zz` 的只写临时空间。 |
| 3. 确定绑定和条件 | 在 `ResolveCallResults` 中保留结果字段编号。利用结果别名消除重复写入。根据实际关键字参数确定效应，保留运行时条件。 | 分别切换 `atomic` 和 `init_cond`。仅取出 `gather_compare` 的字段 1。即使没有绑定变量，字段 0 也保留独立身份，其存储可保持未确定。 |
| 4. 应用降低依据 | 根据选定的降低方案将物理操作数位置映射回原槽位。由后端的纯函数提供原生指令信息，在 DSA-RP 内转换为槽位效应。 | 比较下文的两条行求和路径。同时检查 `transpose`。在相应方案中，Tile 的临时空间参数 3 映射到 Buffer 参数 1。 |
| 5. 保留顺序和通信信息 | 即使没有参与放置的操作数也收集顺序操作。复用 `core_affinity::IsPipeBarrier`。对标志操作保留源和目标流水线、核心及事件 ID。缺乏协议保证时，远端操作何时释放资源保持未知。 | 保留带动态 ID 的 `wait_flag`。硬件 `syncall` 无工作区。软件 `syncall` 同时涉及顺序和 GM 工作区的读写。 |

这五步共同构造一个结果。完成所有适用检查后再提供给调用方。证据冲突时，将受影响的方向保留为未知。
只有在契约确定参数为实际数据输入时才使用默认读。分配对枚举无需处理特定算子的逻辑。

**临时空间验证示例。** 使用 Ascend910 默认流水线和 DSA-RP 检查了一个 16 行的 FP32 内核。
该内核加载 x，计算 `total = row_sum(x, tmp)`，将 x 的每一行除以该行的和并存储结果。
两条路径在分配时都看到两个操作数的 `tile.row_sum`。
Buffer 路径随后生成三个操作数的 `buffer.row_sum`。
以下是该 IR 在分配时由编译器得出的临时空间访问方向。

| 物理列数 | 加载时的有效列数 | Tile 路径 | Buffer 路径 |
| --- | --- | --- | --- |
| 32 | 32 | 不访问临时空间 | 声明写入 |
| 80 | 80 | 未知 | 声明写入 |
| 80 | 32 | 未知 | 声明写入 |

- **Buffer 路径。** 按照 `lower_tile_to_buffer_pass.cpp:1559` 复用
  `FindLogicalBufferAxisRecipe` 和 `SupportsLogicalBufferAxis`。
  源 0 和临时空间 1 保留原槽位。目标 2 映射到 Tile 结果。
  `src/ir/op/buffer_ops/axis.cpp:44` 声明写临时空间数据并读元数据。
  读取元数据不能证明读取了临时空间原有的实际数据。
- **Tile 路径。** `src/backend/ascend/ascend_tile_access.cpp` 中的 A2/A3 辅助函数
  恢复了 `a4bbcf94` 中 `QualifyRowScratch` 对窄行的判断。
  对于受支持的普通 FP16 或 FP32 向量归约，物理行宽不超过 256 字节时，
  即使有效掩码发生变化，一次重复也足够。仍保留源读。
  较宽的行需要确定本次访问时操作数 0 的有效宽度。
  静态查询将临时空间访问保留为未知，有效宽度为动态值时也是如此。
  生产版本的 `test_vec_refill_distinguishes_workspace_from_payload`
  借助额外执行信息识别出 80 列全有效时的临时空间访问。

**工作区原有内容与物理使用。** 工作区读表示消费传入的原有内容。
指令可以写入自身的中间值再读回，整个过程无需读取原有内容。
对于 2 × 80 FP32 行求和，80 列有效时写入临时空间的 `[0, 256)` 和 `[320, 576)`。
64 列有效时一次重复即可完成，无需临时空间。两种情况下都保留源读。

原生 A2/A3 DSA-RP Tile IR 中，`GetRowReductionScratchGeometry` 检查实时有效矩形，
要求有效行数小于 255，行距至多为 255 个完整的 32 字节块。按照 `TRowReduceOps.hpp`，
每行有效字节数不超过 256 时无需临时空间。超过此宽度时，最大值和最小值归约在每行一个
256 字节段内折叠。行求和在不足两次重复时复制一个段，较宽时 `TRowSumOp::FillTmp`
每两次完整重复写入一个段。剩余的单次重复、带掩码的尾部及 `TmpProc` 复用这些段。
四种优化的 FP32 形状保持未知（64 × 128、32 × 256、16 × 512 和 8 × 1024）。

只有目标、指令和描述符契约匹配，才能在两条路径间复用物理临时空间规则。
声明的方向和输出代码中的操作数位置都无法证明实际字节覆盖范围。
只有条件成立、覆盖范围证明该次访问存在重叠、执行模型证明将新增等待时，
识别器才能用临时空间访问作为新增等待的依据。

**索引与掩码访问。** 对于原生 Tile 形式，收集器检查目标和参数个数。
`tile.gather` 和 `tile.gatherb` 读取源 tile 以及索引或字节偏移 tile。
`tile.gather_mask` 读取源数据，并在调用中保留掩码。三个操作均写入新结果。
`tile.gather_row` 读取 GM 参数 1 并更新参数 0。原生 `tile.scatter` 和
A2/A3 的 `tile.scatter_mask` 更新参数 0，读取源数据和存在的索引。
这些绑定更新会保留未修改的元素，对旧值的读取仍为未知。
`tile.mscatter` 读取参数 0 和 1，写入绑定的 GM 目标参数 2。

对于 `tile.gather`，临时空间的读指向调用前已有的数据。A2/A3 的 `TGather.hpp`
在源数据为 16 位时将换算后的偏移写入临时空间，在源数据为 32 位时使用目标。
指令内部随后使用这些偏移，不会增加对调用前数据的读取。A5 的索引 gather 忽略临时空间。
在 A2/A3 上，若收集器无法验证索引类型，或无法证明临时空间与索引的形状和有效范围均匹配，
则将临时空间的写入保留为未知。
选定的 Buffer 方案对两种位宽都声明写临时空间。完成时间和字节覆盖范围仍未确定。

索引类 Buffer 方案要求函数已明确选用 Buffer、签名受支持且输出已绑定。
仅启用 Buffer 的作用域无法证明 `tile.scatter` 独占使用零值基底。
选定该方案后，物理操作数依次为源、索引和目标。绑定的参数 0 写入一次，
不读取旧值。对于 `tile.gather_compare`，掩码视图和完整的底层存储共用逻辑工作区 2。
两处物理写入映射到同一槽位。按顺序排列的目标 4 和 5 映射到字段 0 和 1，
即使某个已绑定字段后续未使用也是如此。稀疏投影保留字段编号，无法据此建立 Buffer 映射。

**标量和 MX 操作数。** 受支持的 `tile.read` 读取 tile 并保留标量索引。
受支持的 `tile.write` 写入参数 0，结果绑定到该参数，旧值读取保持未知。
即使两个名称具有不同的分配根，该绑定仍描述代码生成器对结果的重新绑定。
在 Ascend910 和 Ascend950 上，对于受支持的原生 Vec 访问，PTOAS v0.85 自动同步将
`tgetval` 和 `tsetval` 都放在标量流水线 `S` 上。未支持的签名保留未知流水线。
在 Ascend950 上，`tile.matmul_mx` 和 `tile.matmul_mx_bias` 读取两个矩阵、
两个缩放 tile 以及参数 4 中可能存在的偏置，并写入新结果。
`tile.tget_scale_addr` 绑定句柄，矩阵指令消费其指向的缩放数据。
Ascend910 未提供这两种降低方式。`tile.matmul_mx_acc` 保留独立的累加器读写契约，
没有 `init_cond`。

**迁移验收。** 在分配 pass 的上下文中使用 `testing._collect_dsa_operation_sites(function)`
检查同一个收集器。在 `test_dsa_operation_effects.py` 中比较槽位信息，
在 `test_dsa_reuse_penalty_recognizer.py` 中比较整对分配结果。内部测试接口使用相同的收集器。在覆盖范围查询边界保留对存储、
拼接及绑定缩放提取的现有完整窗口检查。替换原收集器前逐一审查惩罚边的变化。
这些步骤不增加求解器输入，不插入同步，也不改变惩罚策略。

完整的[算子清单](#分配器入口的算子清单)按现有契约和所需的补充检查对上述规则进行分类。

### 2. 一次访问触及哪些物理字节？

**在这次执行中，该操作数使用哪块分配，在这个方向上确切访问哪些字节？**
分别查询存储指令的本地读和 GM 写。两个结果各自都有用。

| 识别器的问题 | 覆盖范围查询提供的信息 | 调用方仍需判断的事项 |
| --- | --- | --- |
| 重新填充能否在不增加等待的情况下复用旧缓冲区？ | 旧访问与新写入的根及精确区间序列 | 写入是否为首次覆盖，旧访问是否仍未完成，放置后是否重叠 |
| 能否忽略中间的操作？ | 空访问，或可以在同一根上比较的范围 | 该操作是否执行，其所有效应是否互不相交或已有顺序约束 |
| 首次 MAD 是否初始化累加器？ | 绑定谓词后分别查询旧值读和写的覆盖范围 | 是否为首次执行的 MAD，写入是否覆盖相关字节 |
| 跨回边时哪些行有关？ | 用各次执行的索引调用同一查询 | 哪些执行可前后相继，哪些窗口可以配对 |

#### 物理访问契约

在 `src/ir/transforms/dsa/access_footprint.{h,cpp}` 中为每个函数建立一个
Pass 私有的覆盖范围分析（`FootprintAnalysis`）。复用 `operation_effects.h` 中的
`OperationSite` 与 `SlotEffects`。两个静态位置可能共享语句编号，两个参数也可能引用同一个值。
用收集到的具体位置及其参数或结果字段标识一次出现。按需查询读或写，无需第二张访问表。
两个查询使用相同的后端、Pass 上下文和函数降低选择，见
`CollectOperationSites`（`operation_effects.cpp`）。
仅凭方向相同无法判断使用 Tile 还是 Buffer 降低方式。

```cpp
struct StorageRef { std::optional<MemorySpace> space; VarPtr base; };
struct ByteRun { uint64_t offset, count, pitch, width; };
struct PhysicalAccess {
  StorageRef storage;
  std::optional<std::vector<ByteRun>> bytes;
};
```

| `bytes` | 含义 | 可以如何使用 |
| --- | --- | --- |
| 有值且非空 | 相对分配根的精确区间并集 | 在共同坐标系中证明覆盖、重叠或不相交 |
| 有值且为空 | 已证明此方向无访问 | 即使根未知也可忽略此方向，其他方向单独判断 |
| `std::nullopt` | 覆盖范围未知 | 保留已知的根或空间。跳过依赖这些字节的证明。 |

默认返回未知。若访问可能发生且根未得到证明，则返回未知。未知的中间访问可能阻止
其别名范围内的证明。它不能作为惩罚证据、证明不相交或消除先前的访问。
独立保留 `may_have_unlisted_effects`。

调用方在 `VisitFacts` 中按 IR 对象身份提供本次执行的已知标量值。查询沿标量 SSA 定义解析，
支持字面量、带检查的索引加法、乘法及正除数的向下取模。单次表达式求值最多访问 32 个节点，
最多沿视图链解析 16 个未缓存的窗口定义。达到限制后，无法解析的结果保持未知。
每个函数只缓存一次静态几何信息。调用方选择执行，并负责路径可行性与放置。

对 `tile.matmul_acc`，当 `p=true` 时，旧值读为空。若 `p=false`，则启用读取，
但仍需证明字节范围。若 `p` 未绑定，则读取未知。写入独立判断。
具备所需事实时，降低规则可以确定原本未知的访问方向。

**精度取舍。** 若存储指令读取 24 字节的实际数据，还可能读取 8 字节的填充区，
则返回未知。24 和 32 都不是精确值。生产版对有方向的存储使用精确行
（`reuse_access_analysis.cpp:790–796`），而 Mat 传输可以使用必定访问的子集
（`reuse_mat_transfers.cpp:133–151`）。暂缓这类部分证明。
先记录未能恢复的生产用例，再考虑增加单独的必定访问集合。
在增加保守上界前，要求有需要证明不相交的具体用例。

**临时空间的生命周期。** 读表示消费传入的内容。在上文有效宽度为 80 列的行归约中，
写覆盖两个临时空间区间。内部回读消费刚写入的值，不引入对临时空间旧值的依赖。
有效宽度为 64 列时，临时空间的读写集合均为空。
检查选定的降低方式前，保留使用情况未确定的临时空间。

重新填充即使已等待临时空间写入完成，也可能仍需等待内部回读。
反过来，若两个已写入的分段中只有第一段被回读，则第一段的晚释放无法证明第二段的重新填充也要等待。
只有对重叠字节的冲突和顺序规则（包括发射与释放）等价时，执行分析才能合并各阶段。
否则应分别分析各阶段，或将该次比较保留为未知。
最后一次使用的时间上界可以证明已有等待涵盖所有使用，单凭它无法证明需要新增等待。
未能解释的内部访问保持未知，不能据此扩大已证明的写入范围。

#### 先解析存储，再应用指令契约

1. **找到分配。** 在对应内存空间内使用 `GetTypeMemRef` 和 `MemRef::base_`。
   从 `allocation_plan.cpp:42–68` 获取本地分配大小，考虑共享成员和声明的容量。
   保留放置问题之外的已知根。若根指针为空，未知访问的影响限于已知的空间，
   空间也未知时则涵盖所有空间。根未知时不生成相对根的字节区间。
   GM 形参名称不同不足以证明互不重叠。
   在 `y = tile.write(x, ...)` 后执行 `tile.add(y, y)` 时，即使两个根标识不同，
   发射器仍将 y 重新绑定到 x（`test_dsa_operation_effects.py:84–101`）。
   绑定结果没有独立写入。冲突解决之前，后续两个操作数和派生视图的根均保持未确定。
   不确定性沿直接复制、分支产出和循环携带的值传播。
2. **证明起点。** 使用已验证的扁平偏移，或从根起点、原生视图索引和继承的行距推导。
   逐层检查视图链，包括汇合点选中的分支。结合定义检查使用
   `include/pypto/ir/transforms/utils/buffer_view_analysis.h:51–59` 中的
   `BufferViewAnalysis`。其默认结果可能以输入自身为根且偏移为零，仅凭这一结果无法证明来源。
   解析后的 `byte_offset_` 已包含槽位偏移（`memref.h:66–67`）。
   若有两个 256 字节的槽位，槽位 1 再偏移 32 字节得到 288。
   验证偏移与选中槽位一致。即使 `[240, 272)` 落在整个 512 字节分配中，
   它仍超出槽位 0 的边界，不能接受。
3. **解析当前描述符。** 两个句柄可以共享存储字节，同时拥有不同的有效范围。
   若通过别名执行的 `tile.set_validshape` 可能改变这个句柄，且无法证明当前有效范围，
   则依赖该范围的方向返回未知。
   复用 `tile_view_semantics.h` 和 `storage_size.h` 处理布局与打包。
   有效形状或分配大小本身均无法证明硬件访问了填充区。
4. **映射选定指令。** 将目标平台和降低方式的检查与字节公式放在一起。契约相同时复用几何计算。
   对起点为零的稠密 8 × 32 FP32 Vec 根，标量索引 (3, 16) 选择 `[448, 452)`。
   发射器按 tile 形状展平索引（`src/backend/ascend/pto_ops_memory.cpp:985,1016`）。
   将带行距的存储指令公式用于标量子视图需要单独证明。同一发射器会省略静态为空的普通存储，
   同时保留带阶段标记的存储（`:568–578`）。不支持的路径保持未知。

一个区间序列（`ByteRun`）描述 `count` 个宽度为 `width` 字节的半开区间，
起点为 `offset + i * pitch`，其中 `0 ≤ i < count`。数量和宽度均须为正。
空列表表示空集。计算偏移和最后一个区间的右端点前先检查算术安全性。
合并相邻行时保留间隙。限制区间序列数量。若发生溢出、几何信息无效或超出表示上限，
则受影响方向的覆盖范围保持未知。不得将部分列表视为精确结果，也不得将计算失败视为不相交。

**嵌套 Vec 切片。** 生产版本的 `test_dsa_rp_nested_store_footprint_uses_native_pitch_once`
使用一个 8 × 32 的 FP32 根，每行 128 字节。在 (1, 8) 和 (2, 8) 处的两次切片，
使最终 2 × 8 视图位于 (3, 16)。起点为 `3 * 128 + 16 * 4 = 448`。
末级标注使用中间宽度，得到 384。存储指令读取 `[448, 480)` 和 `[576, 608)`。
若采用包围区间，就会误认为间隙也被读取。

**Mat 提取。** 将 `test_terminal_mat_slice_pairs` 中的窗口作为几何计算的对照。
使用前必须分别证明两个覆盖范围均精确。在所测 INT8 布局下，
96 × 64 面板的最后 32 行分布在两个条带中。对起始行为 `32*k` 的访问绑定
`k = 2`，得到 `(2048, 2, 3072, 1024)`。结果可以填满整个 Right tile，
而只读取部分 Mat 存储。若重新填充写入相对于 B 的 `[0, 3072)`，
两个候选区间对为 `([2048, 3072), [0, 3072))` 和 `([5120, 6144), [0, 3072))`。
将 A 放在 0、B 放在 3072 时，只有第二对重叠。

#### 已实现的覆盖范围及限制

当函数使用 Tile IR 时，此私有查询验证原生 A2/A3 降低路径。即使一个方向未知，仍单独保留另一方向的结果。
下表列出启用的访问方向。禁用方向的覆盖范围为空。

| 操作 | 证明成立时的精确或空结果 | 缺少证据的情况 |
| --- | --- | --- |
| Vec 加载和存储 | 直接完整对齐加载的写入，以及通过已验证描述符执行普通存储的读取，包括保留行距的切片。静态消除的存储不读取数据。 | GM 字节、分阶段存储、填充不确定或当前描述符可变 |
| 稠密 Vec 指令 | 字面量填充写入整个 tile。逐元素运算和直接浮点转换读写下述已验证的本地 tile。 | 不完整的块、不支持的形式、使用工作区的转换及实时有效范围不确定 |
| 列广播和 gather | TCOLEXPAND 只读取行向量。行轴掩码 gather 写入紧凑结果，支持已验证的对齐单行切片。索引 TGATHER 读取 INT32 索引，仅在数据为 16 位时写临时空间。三者均写入完整结果。 | 掩码和索引 gather 的源字节、部分有效范围、别名或可变描述符 |
| TFILLPAD | 已验证的全有效填充目标支持对齐存储。4 × 8 FP32 源有三行有效时，存储读取 128 字节。 | 生产者的所有访问。分配将两个根合并到同一地址时，PTOAS 选择原地模式并跳过行复制。 |
| Vec 标量访问 | 直接稠密加载或字面量填充中选定的一个元素，含已验证的槽位偏移 | 其他生产者、索引越界或槽位无法解析 |
| 行求和、最大值和最小值 | 对 FP16 和 FP32，可精确确定对齐的源读取、紧凑 DN 列写入及按行距分布的临时空间写入。已证明的路径不读取临时空间旧值。 | 掩码未解析、共享句柄、优化形状或不支持的行距及重复次数 |
| Mat 加载 | 完整对齐的 INT8、FP16 或 BF16 的 ND 或规范分块 NZ 分区写入所有 NZ 组。GM 读取仍未知。 | 不完整的组、无效步长、分区维度不确定或偏移形式不受支持 |
| Mat 提取和移动 | 对齐传输读取选定的 NZ 组，写入完整的 Left 或 Right Tile。INT8 的 Right 路径要求完整的 32 × 32 转置块。 | 缺少索引、布局未经验证或边界处发生取整 |
| MAD 和 FIX | MAD 读取完整的 Left 和 Right 操作数，在完整的物理行跨度上写入完整的 16 × 16 Acc 块。累加时读取同一范围，初始化时不读取旧 Acc，谓词未绑定时 Acc 读取未知。普通 FIX 存储读取自己的完整 Acc 矩形。 | 不完整的块、单行提升、不支持的数据类型组合或 K 大于 4095 |

对于 DSA-RP 本地存储，`TLoadGm2L1Nd2nz` 使用完整分区和 Mat 行距，运行时 GM 索引不影响本地范围。
对于 NZ，分析接受稠密五维步长和单批次分区 `[1, C/C0, R/16, 16, C0]`，其中 C0 为一条 32 字节线包含的元素数。
原生 `CheckNzFormat` 检查批次数、列块数与 C0 的乘积，`TLoadGm2L1Nz2nz` 逐批次执行。
分析检查偏移、两个形状元组、突发次数小于 4096 及行数不超过 65535。
GM 间距过大时逐次传输。96 × 64 INT8 加载在两种布局下都写入 6144 字节。

两种 MAD 形式均读取相同的完整输入，与是否初始化无关。在 `test_partial_box_column_write_preserves_live_suffix` 中，
一次静态 Right 更新将 MAD 写入缩小到 1024 字节，而 FIX 仍读取 2048 字节。部分操作数读取和初始 MAD 写入仍未知。

#### 稠密 Vec 指令和存储描述符

描述符确定存储指令的读取范围。生产者的访问需要独立的指令证明，存储释放也需要单独的证据。

通过普通加载得到全有效的 FP32 Vec `a[4,16]`、FP16 Vec `b[4,16]` 和 FP32 Vec `d[2,32]`，
在下例中改变 `c` 的定义。

```python
c = pl.tile.add(a, a)
return pl.store(c, [0, 0], out)
```

| 定义或使用 | 存储指令的本地读取 |
| --- | --- |
| 4 × 16 FP32 加载或字面量填充 | `[0,256)` |
| `add(a,a)` 或将 b 直接转换为 FP32 | 结果上的 `[0,256)`。加法的每个输入槽读取 256 字节，转换读取 128 字节。 |
| `c = a` 或 `reshape(d,[4,16])` | 共享基址上的 `[0,256)`。定义仅建立描述符。 |
| 复制或变形得到 4 × 16 后在 (1,8) 切出 2 × 8 | `(96,2,64,32)`，覆盖 `[96,128)` 和 `[160,192)` |
| 复制或变形该带行间空隙的切片 | 未知 |

在 `src/ir/transforms/dsa/access_footprint.cpp` 中，新增证明要求原生 A2/A3 Tile IR，
且 `GetFunctionMemoryPlanner(func) == MemoryPlanner::DsaRP`。单个函数委托给 PTOAS 时不适用。
`DefinitionIndex` 按词法顺序记录直接赋值，包括没有操作位置的复制。调用必须同时匹配表达式及其绑定。
冲突沿绑定关系、控制流汇合及循环回边传播。

`DeclaredWindow` 要求本地未固定的 `tile.alloc`、单槽且无槽索引、零偏移，以及各维为正的静态二维普通 Vec，
声明的有效范围覆盖整个 tile。稠密布局的物理字节数、引用大小和分配范围须一致且在 Vec 容量内。
InitMemRef 会清除 MemRef 上的固定标志，因此在分配语句上检查。即使 InitMemRef 为 Vec 形参生成普通分配，
也排除这些形参的基址。

`pto_ops_elementwise.cpp` 中的原生路径包括 FP16 和 FP32 的 add、sub、mul、minimum、maximum 和 abs，
以及 FP32 的 adds、subs 和 muls。字面量 `tile.full` 对 FP16、BF16、FP32、INT16 和 INT32 使用 TEXPANDS。
`pto_ops_cast.cpp` 中的直接 TCVT 路径支持 FP32 与 FP16 或 BF16 之间的双向转换，要求无显式工作区且
`PlanOpScratch` 返回 `NotRequired`。

证明要求后端支持、形状相等、操作数为稠密布局、效应明确，并且只有一个直接绑定且未与参数关联的载荷结果。
生产者的每行须由完整的 32 字节块组成，行距至多为 255 块。转换读取不完整的源块时，
对齐的存储仍可得到精确范围。A2/A3 的 `TBinOp.hpp`、`TBinSOp.hpp`、`TUnaryOp.hpp`
和 `TCvt.hpp` 使用目标的实时有效矩形。目标改变时，所有读写范围均未知。每个输入还须有独立的本地有效描述符。
TADDS 和 TSUBS 的写入还要求源和目标的实时有效形状一致。
在 4 × 16 FP32 加载、加法、FP16 转换和存储的序列中，三个本地缓冲区分别覆盖 256、256 和 128 字节。

对于完整对齐的本地 ND 传输，未绑定的标量形参或循环索引可以选择 GM 起点。
`TLoadGm2ubNd2nd` 和 `TStoreUb2gmNd2nd` 根据分区和 tile 几何信息确定本地突发传输。
已知偏移须满足分区边界。无法解析的表达式及 GM 字节范围仍未知。

复制或变形要求父值已获证明、连续、并非切片，且基址、偏移、数据类型和字节数一致。
复制保留原生视图根和行距。支持的变形会核对请求形状，建立新的视图根和行距，
上例中由 128 字节变为 64 字节。切片继承父值的描述符键，使用原生行距，上述嵌套切片也遵循此规则。

对于本地 `c = a`，带地址的 PTO 在同一地址声明两个 `pto.alloc_tile` 句柄。
将任一描述符缩小到 2 × 16 后，通过另一个句柄存储仍可得到精确范围。
被修改的句柄及其切片的实时有效范围未知。形参复制使用调用者的同一个句柄。
通过两个名称存储的读取范围均未知，使用该形参基址的循环携带加法结果也是如此。

分析在处理完定义后索引修改，包括循环后部的更新。对于符合条件的本地单槽句柄，
仅为失效传播跟踪 `set_validshape` 的绑定关系。无法解析修改对象时，所有 Vec 描述符均失效。
只缓存静态几何信息。每次访问最多解析 16 层动态链，每个标量表达式最多计算 32 个节点。

分配前不同的根可以共用地址。TFILLPAD 的操作效应仍未知。

#### 与生产分支整合

从 `feat/dsa-rp-production` 的 `a4bbcf94` 复用带检查的算术、指令契约和回归用例。
保留当前分支的操作收集器和 IR 工具。生产版 `reuse_footprint.cpp` 还涉及端点选择和
完成证明，这些职责在本设计中属于执行分析。

| 生产分支来源 | 取舍 |
| --- | --- |
| `include/pypto/ir/transforms/utils/physical_access.h:24–77` 和 `tests/ut/cpp/physical_access_test.cpp` | 复用先做减法的边界检查和相邻行合并算法。用一个可选的精确区间序列列表表达条带和尾部。分别测试空集和未知覆盖范围。 |
| `src/ir/transforms/dsa/reuse_footprint.cpp:205–216,379–577,1403–1430` | 改造带检查的偏移计算、视图链校验、存储分区和标量元素定位。重新核实目标、对齐、当前有效范围和发射路径。 |
| `reuse_footprint.cpp:694–846` | 复用 NZ 组间距、完整组及独立尾部的计算。应用公式前，分别验证 Mat 加载、搬移、提取指令的契约和转置模式。 |
| `reuse_access_analysis.cpp:1808` 和 `reuse_footprint.h:159–234` | 保留有效性检查。分配区间编号、遍历、特定配对证明和计价诊断均留在查询之外。 |

#### 物理访问查询实施计划

以 `d0d37c9e` 为起点，参考生产版 `a4bbcf94`。
当前 `reuse_penalty_recognizer.cpp:144–170,212–228` 根据分配大小、有效范围和
特定调用检查判断整窗口访问。新查询必须能区分同一分配上的四字节标量访问、整块读取和
两个分离的行区间。在测试中将这些事实与当前识别器并列验证。保持现有惩罚边路径生效，
避免正常编译时再做一次分析。识别器切换需要后续审查边的差异，超出本里程碑范围。

**1. 用标量访问建立契约。** 在 `src/ir/transforms/dsa/access_footprint.h`
与 `access_footprint.cpp` 中增加上述类型和单一查询。在 `CMakeLists.txt:201–205` 的
`operation_effects.cpp` 旁注册源文件。下列草案展示调用方如何传入原始位置、槽位及方向。

```cpp
enum class Direction { Read, Write };

class FootprintAnalysis {
 public:
  // Constructor and private fields omitted.
  PhysicalAccess Describe(const OperationSite& site, const SlotEffects& slot,
                          Direction direction, const VisitFacts& visit) const;
};
```

- 按基址为分配方案的大小建立一次索引。分析持有该索引，查询时只读。区间编号留在外部。
  复用已收集位置中的结果绑定和操作数位置。第 3 步之前使用空的 `VisitFacts`。
  将 `Never` 映射为有值的空向量。`std::nullopt` 专用于未知。守卫未确定、未建模的 `Submit` 或不支持的已启用效应返回未知。
  绑定结果不重复更新。将根冲突传播至依赖它的使用，保留独立确定的空间信息。
- 使用生产版 `FitsWithin` 的运算检查每个区间序列。确认数量和宽度为正后，要求
  `offset <= extent` 和 `width <= extent - offset`。多行还要求
  `pitch <= (extent - offset - width) / (count - 1)`。构造区间序列前检查索引转换、乘法和加法。
  首版最多保留两个区间序列，足以表达完整 NZ 组和一个尾部。每个序列可以包含多行。
  任何检查失败都放弃整个字节结果。
- 使用 `src/backend/ascend/ascend_tile_access.cpp:50` 的 `SupportsTileScalarAccess`
  及选定的降低方式。先支持原生 A2/A3 上未打包、稠密、可按字节寻址的 Vec 根 tile
  及界内常量索引。要求已识别的所有者，例如已收集位置中受支持的直接加载。仅凭偏移为零不足以证明来源。
  未经验证的转发、视图及汇合点保持未知。证明 `tile.read` 读取或 `tile.write` 写入的元素范围。
  后者的旧值读取保持未知。标量子视图及打包类型也保持未知。
- **验收。** 新增 `tests/ut/cpp/dsa_access_footprint_test.cpp`，在
  `tests/ut/cpp/CMakeLists.txt:28–35` 中注册 `pypto_dsa_access_footprint_test`，
  链接 `pypto_native_objects`，加入私有源目录头文件路径并启用断言。
  检查零长度、边界最后一个字节、无符号溢出、相邻行、间隙及超出区间序列数量限制。
  用标量测试真实查询。上例应得到 `[448, 452)`，绑定结果为空，未绑定索引为未知。

**2. 解析原生视图和对齐的 Vec 存储。** 在同一分析中加入定义索引和
`BufferViewAnalysis`。为每个值缓存一次来源和累计静态偏移。
检查所有者、各级父窗口、继承行距和存储身份。汇合点不受支持、偏移无法证明或容量缺失时返回未知。
仅当原生切片链得到验证且可由中间宽度计算解释差异时，才接受不同的末级标注。

- 一次性为可能修改描述符的操作建立索引。首版中，若句柄可能受影响，则在整个函数内放弃依赖它的几何信息，
  即使更新在文本顺序上出现在访问之后。包括别名链和循环回边。必要时将不确定性扩大至根或空间。
  仅共享字节不足以传递有效范围。
- 改造生产版 `reuse_footprint.cpp:379–577` 中的存储检查。从原生 A2/A3 上普通的 Vec 到 ND
  存储开始。验证分区、支持的数据类型、描述符限制、对齐的起点和行距、完整的 32 字节块及行边界。
  已证明省略时返回空。带阶段标记的存储、填充区访问不确定及不支持的 Buffer 路径保持未知。
  GM 侧独立处理。增加受支持的稠密 Vec 重新填充写作为另一端，验证加载自身的契约
  （生产版 `reuse_footprint.cpp:978–984` 和
  `src/backend/ascend/ascend_tile_access.cpp:216–227,261–263`）。
- 直接 `tile.load` 或使用字面量的 `tile.full` 可以确定稠密 Vec 窗口的所有者。
  仅凭来源无法证明生产者写入的字节。运行时 GM 起点可能使 DMA 的访问范围未知，
  而后续标量元素的本地偏移仍然可以精确确定。
- **验收。** 测试嵌套切片、未访问的间隙、普通零长度情形、带阶段标记的对照和六个 FP32 元素的尾部。
  测试后续别名更新到达下次执行的情形，以及共享存储的两个独立句柄。每个描述符均需独立证明。

**3. 绑定一次执行，无需枚举。** 在 `VisitFacts` 中加入按 IR 身份查询已知标量值的只读接口。
先解析字面量和直接绑定。只计算用例所需且通过检查的整数运算，如按倍数计算行号或取模选择槽位。
不支持的表达式、溢出、路径不明确及缺失值均保持未知。按方向分别绑定 `If(expr, sense)`。
使用现有 `MemRef` 槽位元数据，验证后的偏移只计一次。仅根据已证实的当前描述符和所给值推导变化的有效范围。

- **验收。** 分别用两组绑定及无绑定查询同一位置。交替行用例必须依次返回
  `[0, 32)`、`[64, 96)` 和未知。检查起点 288 字节、跨槽位访问和相互矛盾的偏移。
  将现有 MAD 谓词分别绑定为真、假和未知。即使尚未支持 Acc 几何映射，禁用的读取也应为空。
  启用的读取仍需独立证明字节范围。

**4. 检查内部临时空间使用。** 要求直接加载或字面量填充、独立的 `tile.create` 工作区及无填充的单列结果。
分别检查三处本地分配和描述符修改。源读取使用实时有效行宽和物理源行距。目标步长为一个元素，
紧凑 DN 列写入相邻元素。源读取和结果写入要求完整的块。

- **验收。** 比较 4 × 512 和 8 × 512 FP32。两者的临时空间区间均精确，
  16 字节结果保持未知，32 字节结果精确。

**5. 分别验证分块布局。** 检查 ND 和 NZ 加载、搬移及提取路径，包括转置和对齐。
使用 `reuse_footprint.cpp:246–259,598–673` 的 Acc 分块几何信息评估 FIX 和 MAD。
初始化谓词与字节几何计算保持独立。

- **验收。** 在小型 C++ 用例中对照独立枚举的字节验证紧凑区间表示。
  检查条带间隙、完整组、不满一组的尾部，以及覆盖 Acc 分配中部分完整硬件块的写入。
  检查数据类型和 K 限制。未覆盖完整块的情况（包括 `m == 1` 的提升）应返回未知。
  对每个生产用例按方向分类为精确、空或未知。
  若降低契约仅能证明一个子集，即使运算重现了生产窗口也必须返回未知。
  在此记录受影响的用例和缺失的证明。不得为匹配边数量而放宽精确性要求。

#### 各实施包的验证

在 `AllocateMemoryAddr` 入口处的 IR 上调用 `testing._collect_dsa_physical_accesses(function)`。
`python/bindings/modules/testing.cpp` 中的私有适配器使用 `BufferIRFunctionScope`，
只收集一次位置并构造一次分配方案。每条记录包含 `site`（与操作查询共用的从零开始的位置序号）、
`is_result`、`index`、`direction`、`space`、`base` 和 `runs`。
`python/pypto/pypto_core/testing.pyi` 定义结果类型。未知范围表示为 `None`，空表示为 `[]`。
操作查询仍可在构造分配方案之前使用。Python 适配器只投影结果。在 C++ 中直接测试执行绑定。

使用 `tests/ut/ir/transforms/test_dsa_operation_effects.py:21–48` 的默认流水线捕获方式，
扩展该文件中的标量和分段存储用例。例如，在现有 4 × 16 FP32 Vec 源上，第二条存储读取本地行 1，
而 GM 偏移选择行 2。单行的行距规范化为零后，读结果应为 `[(64, 1, 0, 64)]`。
检查屏障不会改变覆盖范围。保持现有操作事实和 `test_dsa_reuse_penalty_recognizer.py` 中的边预期。

用固定次数遍历索引定义、大小和描述符不确定性。在已有分配方案的前提下，查询构建和一次静态扫描的时间复杂度控制在
O(N log N) 以内，空间复杂度为 O(N)。缓存共享视图链，限制每次查询的表达式计算量。
只在小型测试的独立验证计算中展开行。无需 Pass 选项、求解器修改、新公共 IR 或生产追踪。

每个实施包完成后在实现所在工作树中执行以下检查。

```bash
source .claude/skills/testing/load-env.sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel "$PYPTO_BUILD_JOBS"
ctest --test-dir build -R pypto_dsa_ --parallel "$PYPTO_TEST_JOBS" --output-on-failure
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python -m pytest tests/ut/ir/transforms/test_dsa_*.py -n "$PYPTO_TEST_JOBS"
```

最终验收时运行全部原生测试及 `tests/ut/ir/transforms/test_allocate_memory_addr_pass.py`，
然后检查两种语言的文档。提出整分配对识别改动前，审查尚未支持的方向。
合并整体重设计之前，将验证后的查询接入生产路径或删除未使用的路径。
测试投影不得包含独立的识别逻辑。

## 从访问事实到放置

[复用识别的设计原则](dsa-rp-recognition-principles.md)说明如何判断风险是否会带来新的等待。
按候选基址平移两个精确集合。在同一次可行执行中，交集非空可以证明共享字节，
不相交可以排除这对访问的字节冲突。覆盖范围未知时，字节重叠情况未确定。
部分重叠不能证明完全覆盖写。保留同一次执行中的区间配对。
将无关迭代的区间交叉组合可能产生虚假风险。若展开超过限制，应完整跳过该证据。
空的字节覆盖范围不产生证据。求解器中的空窗口列表会按两个完整分配计价。

[求解器](dsa-rp-design.md)已能在候选基址下测试成对窗口，每条记录只计一次代价。
当前 `RecognizedReusePenalty` 和 `memref_dsa_adapter.cpp` 只传递整分配对。
后续改动需在这一边界保留窗口。无需为每次放置重新运行同步分析。
数据流偏好和时序校准与新增依赖的证据分别处理。

## 分配器入口的算子清单

在 `5d2ba7a5`，PyPTO 注册表公开了 **152 个 Tile 算子**。
其中 **78 个**可以优先考虑用 `DescribeOperation` 中的两条通用规则处理。
这些数字统计符合建议规则的算子名称，无法据此推算实际调用次数、完整的字节覆盖率或性能。
同一名称可能对应多个签名，某些操作也可能在分配前被替换。

| 建议处理方式 | `NoAccess` | `Functional` | `Unknown` | 总计 |
| --- | ---: | ---: | ---: | ---: |
| 保留位置，无实际数据访问 | 12 | 0 | 0 | 12 |
| 读 tile 输入并写 tile 结果 | 0 | 66 | 0 | 66 |
| 核对实际操作数角色或降低方式 | 0 | 11 | 46 | 57 |
| 检查先前 pass 产生的替代操作 | 0 | 5 | 4 | 9 |
| 需要协议或目标契约 | 0 | 0 | 8 | 8 |
| **总计** | **12** | **82** | **58** | **152** |

列来自 `GetExecutionMemoryAccessEvidence()`，行表示设计建议。
每个名称按首先需要关注的问题只列一次。描述调用时，仍要分别处理角色、效应和绑定。
这些分组用于审查，无需新增枚举或按名称分派的表。下列清单省略 `tile.` 前缀。

### 通用规则

对于 `NoAccess`，保留声明、视图来源和标量依赖。声明不会初始化对应的存储。

| 用途 | 数量 | 名称 |
| --- | ---: | --- |
| 存储声明与绑定 | 4 | `alloc`、`create`、`bind_reserved_mat`、`bind_scale_addr` |
| 视图与描述符更新 | 5 | `reinterpret_view`、`reshape`、`set_validshape`、`slice`、`transpose_view` |
| 标量执行标识 | 3 | `get_block_idx`、`get_block_num`、`get_subblock_idx` |

对于以下 `Functional` 算子，访问实际 tile 输入及 tile 类型的结果。
保留标量依赖，跳过未传入的可选操作数。广播算术的两个输入都携带数据。
例如，`col_expand_add` 消费两个输入，而单独的 `col_expand` 仅使用第一个输入的形状。
即使发射流水线和字节布局不同，矩阵乘和向量加也能采用同一效应规则。

| 用途 | 数量 | 名称 |
| --- | ---: | --- |
| 一元运算与标量算术 | 15 | `abs`、`adds`、`divs`、`exp`、`fmods`、`log`、`lrelu`、`maximums`、`minimums`、`muls`、`neg`、`recip`、`relu`、`sqrt`、`subs` |
| 二元运算与进借位算术 | 11 | `add`、`addc`、`addsc`、`div`、`fmod`、`maximum`、`minimum`、`mul`、`sub`、`subc`、`subsc` |
| 逻辑、移位与比较 | 11 | `and`、`ands`、`cmp`、`cmps`、`not`、`or`、`ors`、`shl`、`shls`、`shr`、`shrs` |
| 广播算术 | 13 | `col_expand_add`、`col_expand_div`、`col_expand_expdif`、`col_expand_max`、`col_expand_min`、`col_expand_mul`、`col_expand_sub`、`row_expand_div`、`row_expand_expdif`、`row_expand_max`、`row_expand_min`、`row_expand_mul`、`row_expand_sub` |
| 归约与数据变换 | 8 | `col_max`、`col_min`、`col_prod`、`concat`、`dequant`、`fillpad_expand`、`mrgsort_format1`、`quant` |
| 生成结果 | 2 | `full`、`random` |
| 矩阵乘、偏置与缩放 | 6 | `gemv`、`gemv_bias`、`gemv_mx`、`gemv_mx_bias`、`matmul`、`matmul_bias` |

### 需要进一步检查的调用

先使用已有注册表事实，再解决剩余问题。同一算子可能需要以下多项检查。

| 用途 | 数量 | `Functional` | `Unknown` |
| --- | ---: | --- | --- |
| 传输与可选控制 | 7 | `load`、`move` | `store`、`extract`、`extract_into`、`gather_row`、`assemble` |
| 标量元素访问 | 2 | — | `read`、`write` |
| 描述符与数据角色 | 2 | — | `col_expand`、`row_expand` |
| 累加器绑定与初始化 | 4 | `gemv_acc`、`gemv_mx_acc`、`matmul_acc` | `matmul_mx_acc` |
| 带缩放的矩阵输入 | 2 | — | `matmul_mx`、`matmul_mx_bias` |
| 归约临时空间 | 9 | — | `col_argmax`、`col_argmin`、`col_sum`、`row_argmax`、`row_argmin`、`row_max`、`row_min`、`row_prod`、`row_sum` |
| 数学运算与选择的临时空间 | 11 | `cast`、`ci`、`sels` | `prelu`、`rem`、`rems`、`row_expand_add`、`rsqrt`、`sel`、`xor`、`xors` |
| 临时空间、元组字段与布局转换 | 5 | `sort32`、`tmov_x2zz`、`tquant_mx_raw` | `mrgsort_format2`、`transpose` |
| 索引与掩码访问 | 8 | — | `gather`、`gather_compare`、`gather_mask`、`gatherb`、`mgather`、`mscatter`、`scatter`、`scatter_mask` |
| 填充、有效范围与局部输入 | 7 | — | `fillpad`、`fillpad_inplace`、`part_add`、`part_max`、`part_min`、`part_mul`、`tri` |

- **操作数身份与访问方向。** 保留 GM 端点、标量索引和可选的缩放 tile。
  区分描述符与实际数据，也要区分真正的目的操作数和绑定的结果。对于 `assemble`
  和 `write`，函数式更新保留未修改的数据。推断对这些字节有物理读取需要单独的证据。
- **初始化与结果绑定。** 仅对带初始化条件的签名，才用条件判断是否读取累加器。
  MX 累加形式没有 `init_cond`。对于 `gather_compare` 和 `tquant_mx_raw`，
  分别记录两个结果字段以及写入的工作区参数。
- **可选和可变操作数。** 在 `mrgsort_format2` 中，最后一个操作数为临时空间，
  之前的两到四个操作数为数据源。在 `mgather` 中，槽位 2 可能缺省、
  是有效形状或是 GM 临时空间。先解析签名，再判断哪些操作数访问数据。
- **特定降低方式的使用情况。** 单凭临时空间声明无法证明存在读取。
  例如，`col_sum` 有单输入形式和带临时空间的形式。`transpose` 可能使用临时空间，
  也可能采用另一条路径。索引、掩码和部分有效访问的范围留给覆盖范围查询处理。
  即使已知会读源数据，访问范围也可能未知。

这些行描述注册表中的处理分类。收集器在本地解析上文所述的受支持形式。
在 Mat 元素模式下，`mgather` 写入参数 2 的 GM 临时空间，不读取其中的原有数据。
具体的字节覆盖范围仍未确定。
其余数学运算与选择形式 `prelu`、`rem`、`rems`、`rsqrt`、`sel`、`xor` 和 `xors`
仍缺少完整的局部契约。`fillpad`、`fillpad_inplace`、`part_add`、`part_max`、
`part_min`、`part_mul` 和 `tri` 也存在相同限制。保留已声明的工作区信息，
缺乏依据的数据访问方向保持未知。

### 前序降低与协议边界

对于以下九个名称，检查实际到达 `AllocateMemoryAddr` 的操作。
`LowerCompositeOps`、`FlattenTileNdTo2D`、散射转换和 `ExpandMixedKernel`
可能替换原始调用。使用替换后的实际操作。例如，Tile 路径将两个 tile 输入的
`select` 降低为 `create` 和 `sel`。在分配时，声明没有实际数据访问，
替换后的 `sel` 方向仍未知。保留下来的形式需要各自的依据。

| 用途 | 数量 | `Functional` | `Unknown` |
| --- | ---: | --- | --- |
| 复合操作 | 4 | `cos`、`select`、`sin` | `tquant_mx` |
| 批次展平与散射转换 | 3 | `batch_matmul`、`batch_matmul_acc` | `scatter_update` |
| 混合内核边界 | 2 | — | `aic_gather`、`aiv_shard` |

以下八个条目的执行证据均为 `Unknown`。
保留已知效应，缺少依据的发射和释放事实保持未决。

| 用途 | 数量 | 名称 |
| --- | ---: | --- |
| 跨核传输与所有权 | 6 | `mark_remote_written`、`tpop_from_aic`、`tpop_from_aiv`、`tpush_to_aic`、`tpush_to_aiv`、`tpush_to_aiv_direct` |
| 地址状态或未确定的降低方式 | 2 | `tget_scale_addr`、`expands` |

写入可能由对端执行。例如，A5 代码生成将 `mark_remote_written` 视为对已发生写入的记录。
`tget_scale_addr` 绑定派生地址。仅凭这两种声明均无法推断普通的本地数据写入。
对于 `expands`，先确认存在受支持的降低方式，再推断标量填充。

对于受支持的二维 Acc tile，无切分的 `tile.tpush_to_aiv` 读取实际数据参数 0，
从不写入该参数。此分析覆盖显式指定 `split=0` 的原生形式。确认已选用 Buffer 后，
`buffer.peer_push` 读取同一参数，省略切分参数时默认为零。仅启用 Buffer IR
无法提供这一依据。该传输仍可能存在未列出的效应，顺序、流水线、字节覆盖范围和源释放时机均未知。
推送 GM Tensor 条目会释放描述符。反向、直接、切分及带通道步长的传输各自需要独立依据。

### Tile 计数之外的相关位置

分布式命名空间还有四个公开传输操作 `pld.tile.get`、
`pld.tile.put`、`pld.tile.remote_load` 和 `pld.tile.remote_store`，
以及内部的 `pld.tile.get_async` 和 `pld.tile.put_async`。这六个操作的执行证据均为
`Unknown`。在有依据时记录本地操作数、结果绑定、会话和临时空间效应。
仅凭远端目标可见性无法证明本地源已释放。

38 个公开的系统操作也需要单独检查，因为即使没有 Tile 结果，操作也可能影响顺序。
保留实际作用范围、事件标识和所有内存操作数。例如，`syncall` 可能带有 GM 工作区，
而 `set_quant_vector` 消费控制 tile。不能将所有系统调用都视作完成屏障。
`set_ffts`、`set_quant_scalar` 和 `set_quant_vector` 等设备控制操作仍缺少完整的局部描述。
事件配对和字节范围由独立查询处理。

| 用途 | 数量 | 名称（省略 `system.`） |
| --- | ---: | --- |
| 流水线屏障 | 8 | `bar_all`、`bar_fix`、`bar_m`、`bar_mte1`、`bar_mte2`、`bar_mte3`、`bar_s`、`bar_v` |
| 信号与等待 | 9 | `set_flag`、`wait_flag`、`sync_src`、`sync_dst`、`set_intra_block`、`wait_intra_block`、`sync_set`、`sync_wait`、`syncall` |
| GM 顺序和缓存控制 | 2 | `fence`、`cacheinvalid` |
| 流水线初始化与缓冲区所有权 | 10 | `aic_initialize_pipe`、`aiv_initialize_pipe`、`get_buf`、`rls_buf`、`import_peer_buffer`、`reserve_buffer`、`talloc_to_aic`、`talloc_to_aiv`、`tfree_to_aic`、`tfree_to_aiv` |
| 设备状态与控制操作数 | 3 | `set_ffts`、`set_quant_scalar`、`set_quant_vector` |
| 标量查询与任务控制 | 6 | `available_aiv_count`、`available_cluster_count`、`task_dummy`、`task_invalid`、`task_is_valid`、`set_outer_calendar_hash` |

### 如何检查清单

按命名空间筛选 `ir.get_public_op_names()`，对每个 Tile 名称查询
`testing.get_execution_memory_access_evidence(name)`。
与 `src/ir/op/tile_ops/` 以及 `src/ir/op/distributed/async_session.cpp`
中的内部传输注册交叉核对。对于条件性角色，检查 `src/backend/ascend/` 中的实际降低方式。
注册有变化时重新检查。计数涵盖所列命名空间中的全部公开名称，无论具体目标是否支持。
其他 IR 家族，包括 Tensor、Buffer、Reg 和 SIMT，不在本清单范围内。

## 参考测试和设计来源

以生产版本 `a4bbcf94` 在 `tests/ut/ir/transforms/` 下的测试为验收用例。
在 `test_dsa_execution.py` 中检查操作数角色和绑定，在
`test_dsa_reuse_penalty_recognizer.py` 中检查视图行距，
在 `test_dsa_mat_refill.py` 中检查分段读取，在 `test_dsa_dynamic_store.py`
中检查每次迭代的配对。先比较访问事实，再比较有无屏障、索引是否独立时的风险。
仅凭地址一致无法验证规则。

本设计借鉴 [MLIR 按操作数描述内存效应](https://mlir.llvm.org/docs/Rationale/SideEffectsAndSpeculation/)、
[缓冲化的结果绑定](https://mlir.llvm.org/docs/Bufferization/)和
[LLVM 基于位置的别名查询](https://llvm.org/docs/AliasAnalysis.html)。
相对字节区间和发射信息来自 PyPTO 的降低契约。
