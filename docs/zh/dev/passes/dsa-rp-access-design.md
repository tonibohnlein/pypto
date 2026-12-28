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
整缓冲区识别器将这些记录映射到已知的分配对象。下文的覆盖范围查询仍处于设计阶段。
以下草案说明两个查询如何配合。

```cpp
auto effects = DescribeOperation(site, backend, lowering);
index.RecordSite(site, effects);

// Later, for an execution under consideration
auto bytes = DescribeFootprint(index.GetAccess(id), storage, bindings);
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

`src/ir/transforms/dsa/operation_effects.cpp` 访问分配器入口处扁平语句中的调用和异步提交。
每个位置保留原始操作和可选的 SSA 结果。绑定到参数的结果字段也保留自身绑定和参数索引，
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
拟议的覆盖范围查询可在具体执行时进一步确定未知的临时空间访问。
以 A2/A3 上普通原生行求和为例，源和临时空间均为 2 × 80 的 FP32 tile，
行距均为 80 个元素，两行均有效。源有 80 列有效时，归约使用临时空间，
访问其每行前 64 个元素。相对于临时空间起点的字节区间为 `[0, 256)` 和 `[320, 576)`。
源有 64 列有效时，一次重复即可完成，无需临时空间。两种情况下都保留源读。
此例要求上述布局和实际有效宽度。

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

在给定循环索引和条件下解析一个访问位置。未绑定的值保持未知。
调用方选择迭代访问。覆盖范围查询（footprint query）无需选择最后一次迭代，也不比较两个操作。

```cpp
struct ByteRun { uint64_t offset, count, pitch, width; };
struct Footprint {
  StorageRef storage;
  Runs guaranteed;
  std::optional<Runs> possible;
};
```

`storage` 标识内存空间和分配根，若未解析则标识受影响的范围。
对于发生的访问，**必定访问集合 ⊆ 实际访问集合 ⊆ 可能访问集合**。
两个空集表示没有访问字节。缺失上界表示覆盖范围未知。
一个 `ByteRun` 描述 `count` 个宽度为 `width` 的半开字节区间，
相对于根的起点为 `offset + i * pitch`。单行表示连续区间。
分段布局使用有界列表。暂不引入通用的符号集合运算。

用 `MemRef::base_` 标识分配。起点可以使用已证明正确的扁平偏移，
**也可以**从根起点、组合后的视图索引和继承的行距推导。已解析的槽位偏移只计一次。
Vec 视图复用 `include/pypto/ir/transforms/utils/buffer_view_analysis.h` 中的
`BufferViewAnalysis`。布局和打包使用 `tile_view_semantics.h` 和 `storage_size.h`。
检查算术运算和根边界。无论是分配大小还是逻辑有效形状，都无法证明硬件会访问填充区。

**嵌套 Vec 切片。** 生产版本的 `test_dsa_rp_nested_store_footprint_uses_native_pitch_once`
使用一个 8 × 32 的 FP32 根，每行 128 字节。在 (1, 8) 和 (2, 8) 处的两次切片，
使最终 2 × 8 视图位于 (3, 16)。起点为 `3 * 128 + 16 * 4 = 448`。
末级标注使用中间宽度，得到 384。存储指令读取 `[448, 480)` 和 `[576, 608)`。
若采用包围区间，就会误认为间隙也被读取。

**Mat 提取。** 在 `test_terminal_mat_slice_pairs` 测试的 INT8 布局下，
96 × 64 面板的最后 32 行分布在两个条带中。对起始行为 `32*k` 的访问绑定
`k = 2`，得到 `(2048, 2, 3072, 1024)`。结果可以填满整个 Right tile，
而只读取部分 Mat 存储。若重新填充写入相对于 B 的 `[0, 3072)`，
两个候选区间对为 `([2048, 3072), [0, 3072))` 和 `([5120, 6144), [0, 3072))`。
将 A 放在 0、B 放在 3072 时，只有第二对重叠。

## 从访问事实到放置

[复用识别的设计原则](dsa-rp-recognition-principles.md)说明如何判断风险是否会带来新的等待。
在候选基址下，可能访问集合不相交可以排除字节冲突。
必定访问集合相交能证明在该次可行执行中存在共享字节。否则字节重叠情况未确定。
部分重叠不能证明完全覆盖写。保留同一次执行中的区间配对。
将无关迭代的区间交叉组合可能产生虚假风险。若展开超过限制，应完整跳过该证据。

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
