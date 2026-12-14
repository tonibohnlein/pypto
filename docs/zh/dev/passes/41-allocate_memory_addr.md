# AllocateMemoryAddr Pass

为已有分配所支持的 MemRef 分配实际内存地址。

## 概述

该 Pass 为非 DDR 的 MemRef 分配具体地址。`tile.alloc` 语句声明分配根和大小，
因此其 Ptr 结果与 Call 参数保持不变；带地址的 MemRef 位于 tile 和 tensor 类型上。
它还会在 PTO codegen 之前解析 `system.reserve_buffer(base=AUTO)`。地址放置由
`MemoryPlanner` 选择：

- `PYPTO` 在 `MemoryReuse` 之后使用确定性的顺序分配器。
- `DSA_RP` 在进程内构建并求解带复用惩罚、受容量约束的动态存储分配问题。
- `PTOAS` 跳过本 pass，把地址分配交给 ptoas。

**核心职责**：

- 从 TileType 变量中收集唯一的 MemRef 对象
- 在每个函数中把 `system.reserve_buffer` 的 base 解析成显式地址
- 在每个独立内存空间内分配对齐地址
- `DSA_RP` 在满足容量的放置中保持正确性约束并最小化已识别的高代价复用
- 更新所有变量类型 (Type) 中的 MemRef 地址
- 保留 `tile.alloc` 指针声明，同时更新所有 MemRef 使用点

**使用时机**：代码生成前的最后一个内存管理 pass。`PYPTO` 下它在
`MemoryReuse` 之后运行；`DSA_RP` 下跳过 `MemoryReuse`，本 pass 直接消费
`MaterializeSemanticAliases` 产生的分配身份。

## API

| C++ | Python | 级别 |
| --- | ------ | ---- |
| `pass::AllocateMemoryAddr()` | `passes.allocate_memory_addr()` | 函数级 |

**工厂函数**：

```cpp
Pass AllocateMemoryAddr();
```

**Python 用法**：

```python
from pypto.pypto_core import passes

alloc_pass = passes.allocate_memory_addr()
program_with_addrs = alloc_pass(program)
```

编译时显式选择 DSA-RP：

```python
from pypto.ir import compile
from pypto.pypto_core import passes

compile(program, memory_planner=passes.MemoryPlanner.DSA_RP)
```

## 算法

1. **收集 MemRef**：遍历函数，收集唯一分配身份及其 view。
2. **解析 reserve_buffer**：为 AUTO 预留区分配显式 base，并把这些范围从普通
   放置中排除。
3. **选择放置**：
   - `PYPTO`：按名称排序 MemRef，并顺序分配对齐地址。
   - `DSA_RP`：构建下述进程内问题并运行 canonical greedy。
4. **原地更新**：使用 `MemRefUpdateMutator` 完成以下操作：
   - 将变量类型（TileType/TensorType）中的旧 MemRef 引用替换为包含实际地址的新 MemRef
   - 把 `system.reserve_buffer` 的 kwargs 改写为显式 `base`

### DSA-RP 策略

每个片上内存空间都是独立的固定容量 arena。强制别名物化后的每个分配身份成为一个
buffer，带有字节大小、对齐和保守的半开生命周期。问题包含：

- 生命周期干涉、预留范围、语义 no-alias、目标 hazard 和请求的流水线 stage
  分离等**硬约束**；作者声明的 `pl.MemRef`
  分配还会与同一内存空间中的其他所有分配建立硬分离。多 slot 声明会作为覆盖完整
  声明范围的单个 buffer 放置，同时每个成员保留其常量或运行时选择的 slot 偏移。
  对于注册为支持函数式原地执行的算子，输入的最后一次读可以与输出写共享算子边界，
  但两个分配必须使用相同基址或完全分离。相同基址允许 A5 窄化转换等安全的不同大小操作；
  交错重叠仍被禁止。目标特定的 no-alias 规则优先：A2/A3 窄化转换即使位于同一算子边界，
  源与结果也必须使用分离的存储。输入 view 必须可证明从其分配载体的基址开始；偏移非零或
  未知时，该根分配会保持存活直到写入结束。同一根分配的每个输入 view 都必须满足此条件，
  而不是仅检查其中一个；
- 对生命周期兼容的物理复用，如果内置 recognizer 将其识别为跨 resource WAR 或 WAW
  handoff，则加入**带权重的软边**；
- 硬 arena 容量。容量与正确性绝不会为了降低复用代价而放宽。

在 A2/A3 上，`tile.row_expand_add` 的 FP32 标量列广播形式允许结果在最后一次读取
矩阵输入时复用其基址。后端检查参数个数及矩阵的稠密布局。分配器还要求矩阵持有底层
存储，因为从零偏移开始的窗口仍可能沿用更宽的父矩阵行距。广播列保持独立。
打包列和显式 scratch 重载遵循各自的原生内存访问约定。

`tile.sel` 显式声明值操作数的读取、结果写入和 scratch 写入。DSA-RP 可以让结果复用
最后一次使用的值操作数基址，但 mask 和 scratch 仍受 no-alias 约束。scratch 还保留
跨循环迭代的 written-workspace hazard 约束；访问证据不会覆盖这些正确性约束。

### 识别 handoff

只有当较早分配的访问尚未被保证在较晚分配的首次写入之前完成时，复用才值得计费。
因此 recognizer 为每个分配保留在保证执行顺序下的 **maximal access** 以及完整的
**minimal initial-write frontier**，而不是每个 resource 只保留一个访问。把 maximal
access 排在新的首次写入之前，也就排好了其余所有访问；已经排在同一分配的另一个访问
之前的访问不可能产生 handoff，会被丢弃。

当较早分配的某个 maximal access 与较晚分配的某个首次写入使用**两个不同的抽象
resource**，且两个分配的访问集合完整、已分类、覆盖整个分配，并且首次写入已验证时，
该 pair 会被晋升。相同 resource、部分 view、结构有歧义以及访问不完整的情形不加惩罚；
已因正确性或流水线意图分离的 pair 同样不加惩罚。同一算子的两个端点属于该算子契约的
原地别名问题，而不是可选复用，交由上面的 same-base-or-disjoint 关系处理。

访问由与目标无关的 route 标识，即其源和目标 memory class，它指明必须完成的引擎类别。
当前 backend 提供算子的下发流水线（issue pipe）。无法分类的访问会使其所在的分配不满足
识别条件。recognizer 不调用也不模拟 ptoas。

Tile 降低路径还识别带静态显式 ND 分区的普通 Vec 到 GM `tile.store`。它证明该分区按行优先
顺序读取整个本地分配，且传输长度由完整 DMA 块组成。紧密连续的 reshape 和保持物理字节
顺序的重解释视图可以提供这一证明。部分传输、带行间距的视图、打包传输、原子存储和
FIXPIPE 传输不满足条件。这类 MTE3 末次读取可以与同一分支和循环上下文中随后精确写入
整个分配的 MTE2 加载形成复用惩罚。从 store 的结果重新加载，或从已知具有相同 GM 基址的
张量加载，都不能作为这项新增惩罚的依据。这样的 GM 依赖可能在任何本地放置下都需要排序。
这些向量关系仍使用单位代价。

A2/A3 Tile 路径还采用以下两项放置偏好。

- 末尾存储可以将类型转换结果中完全有效、连续的前缀展平。先证明切片范围，再将其
  reshape 为单行。只对 MTE3 实际读取的字节与下次迭代开头各个完整 MTE2 输入之间的
  重叠计价，包括稠密的 FP32 列向量。扫描有界，遇到无法证明的输入或 GM 依赖即停止。
  所有调用方都必须证明 GM 存储互不重叠。以块数为步长的顺序循环是否存在回边取决于
  启动参数，代价描述这种可能性。对齐加载仍可使用转换结果中未被存储读取的尾部。
- 当连续的矩阵乘法使用相同左操作数，且各自的 BF16 右操作数由同一 Mat 源提取时，
  复用上一项 Right 范围计一个单位。在同一循环内，若两次累加器存储由不同且相容的
  条件保护，共享地址可能导致完成等待移至条件之外。当已有关系恰好只有一端属于
  上述填充序列时，代价提高至两个单位。序列内部的复用保留原代价。

这些偏好只影响放置，硬分离约束、容量、操作顺序与同步插入机制均保持不变。

在 A2/A3 的 Tile 路径中，单输入列广播 `tile.col_expand` 的第二个参数提供
实际数据，第一个参数提供结果的形状和有效范围。当目标的有效行数为正且有效列
覆盖整行时，recognizer 可以证明该指令读取整条对齐的源行。当独立分配中的
目标连续且完全有效时，可以证明写入覆盖整个目标分配。
`tile.gather_mask` 从一个源中选取元素，并将其紧凑地写入独立结果。对于
支持的静态掩码和连续、完全有效的形状，可以证明结果覆盖整个分配，同时源
只记录访问范围的上界。掩码 gather 的源不能作为精确交接的依据。索引 gather
具有独立的索引和临时空间参数，在所选 Buffer IR 路径上也保留原有的保守分类。
A5 使用不同的原生访问形式，因此不采用这些证明。

当两个端点均精确覆盖各自整个分配，并处于同一分支和循环上下文中时，这些
操作数证明可以为正向 Vec/DMA 交接添加惩罚。例如，普通的 Vec store
可以读取固定掩码 gather 的结果，之后将空间交给独立的全 Tile 填充。
新增证明保留原有惩罚边、硬分离和生命周期约束。

Ascend 将 `pld.tile.remote_store` 降低为向对端内存分区写入的 `pto.tstore`。
识别器尚无事件可证明传输何时释放本地源 Tile，因此访问报告将 `local_source_completion`
记为 `unknown_remote_release`。独立 GM 传输的顺序只能确定该传输自身的依赖关系。

对于新产生结果的矩阵乘法或 `tile.matmul_acc` 的累加器操作数，诊断会区分初始化与累加。
对于最多两层静态次数顺序循环，诊断分别报告按词法顺序的第一个迭代组合和其余组合，
总预算为八个组合。例如，`range(4)` 中的 `init_cond=(k == 0)` 在第一次迭代初始化，随后三次累加。
动态边界、可能跳过或无法确定的执行，以及超过预算的迭代空间均保持未知。
部分 Tile 的乘积已初始化时，同一分配中的其他字节仍可能存活，因此该信息不足以证明整个分配已被写入。

`testing.explain_dsa_reuse_penalties` 在放置前解释指定的 interval pair。结果包含实际生成的
惩罚边、产生所查询边的规则、操作数角色和访问范围，以及已证明的 GM 值依赖。
如果操作数规则找到正向交接见证，报告也会包含该见证。局部访问的异步完成状态与
GM 依赖和索引中的执行顺序分别报告。

对于累加器交接，可选的 `program` 参数提供调用方的存储证据。
`gm_disjoint_parameters` 列出在该程序所有调用点均已证明存储不相交的参数索引对
（FIX 写入的目标、MAD 输入加载的来源），包括转发包装函数和异步提交。
新建的 `tensor.create` 与其他仍存活的新分配或传入参数占用不同的存储。
两个外部参数、缺失的实参或无法追溯的视图会使关系保持未知。
只有所有尚未完成的 GM 加载均有证据时，才能据此通过诊断字节窗口的 GM 检查。
FIX 完成状态和实际放置策略仍然独立判断。
如果首条 MAD 读取累加器原值，诊断会报告 `accumulates_live_value`。
当首条 MAD 需要旧值、FIX 读取已完成或 GM 依赖尚未确定时，诊断不会给出字节窗口。

操作数的可选字段 `physical_footprint` 仅供测试使用，给出 A2/A3 Tile 路径上普通 Vec 到 ND
store、密集字面值填充和分块布局累加器 MAD 的字节界限。每个集合由相对于分配基址的 `offset`、行数 `rows`、以字节为
单位的行距 `pitch` 和行宽 `width` 表示。第 `i` 行覆盖
`[offset + i * pitch, offset + i * pitch + width)`。`logical_valid_rows` 描述有效元素所在的字节。
当访问执行时，`must` 和 `may` 分别是 store 实际读取或填充、MAD 实际写入的物理字节下界和上界。
`None` 表示界限未知。零行表示空集，例如 Tile 降低阶段省略的静态空普通 store。
已证明覆盖整块分配的密集填充具有相同的写入上下界。`tile.set_validshape` 仍然只访问元数据。

对于支持的 MAD，Left 操作数给出有效行数，Right 操作数给出有效列数。当 MAD 写入所有物理行且列数是
16 的整数倍时，写入的完整块在普通 A2/A3 累加器中构成一个连续前缀。例如，即使分配器预留了 32 KiB，
16 × 256 的 INT32 乘积也只写入 16 KiB。初始化和累加具有相同的写入界限。只有证实为初始化且覆盖整个
预留区的写入才能证明整块分配的首次写入覆盖。对于不完整的块或无法确定的描述符，物理界限仍然未知。

普通 store 降低为 `pto.partition_view` 和 `pto.tstore`。分析要求二维 ND 目的张量、静态源范围、
已验证的本地分配和对齐的源几何。分析使用继承的物理行距组合嵌套子视图的偏移，并验证切片尺寸和
显式指定的有效范围是否与推导结果一致。InitMemRef 可能根据中间视图的逻辑宽度标注嵌套切片，
而原生子视图保留物理行距。遇到符号化或
相互冲突的有效范围更新、不明确的存储归属、不支持的布局或目标，以及描述符限制时，
`reason` 会说明无法给出界限的原因。诊断以紧凑形式表示各行，无需展开，并独立于放置规则使用的字节区间。

对于物理行宽为八个元素、有效行宽为六个元素的四行 FP32 或 INT32 Tile，读取下界为
`[0,24)`、`[32,56)`、`[64,88)` 和 `[96,120)`。读取上界覆盖经验证的 128 字节分配。
`TStoreUb2gmNd2nd` 描述四次 24 字节的 burst，UB 间隔以 32 字节块计数。A2/A3 将传输降低为
`copy_ubuf_to_gm_align_b32`。burst 描述符规定必须读取的有效元素，填充字节是否会被物理读取仍未知。
[固定版本的 burst 描述符](https://github.com/hw-native-sys/pto-isa/blob/01439aa71c1affc1751d60efa55324978bcfc533/include/pto/common/arch/memory/tstore_common.hpp#L365-L395)、[固定版本的 A2/A3 实现](https://github.com/hw-native-sys/pto-isa/blob/01439aa71c1affc1751d60efa55324978bcfc533/include/pto/npu/a2a3/TStore.hpp#L18-L30)。

`testing.explain_dsa_loop_placement(function, offsets)` 用放置前的 interval ID 指定 Vec
绝对基址，并使用分配 pass 构建的严格 DSA 问题验证这些基址，包含当前后端的容量、对齐、
保留前缀及硬别名约束。`peak_vec_bytes` 包含保留前缀。诊断支持 A2/A3 Tile IR，函数只能
在 Vec 池分配，并且只能有一个包含直线局部访问的顶层顺序循环。函数可以接收 GM 张量参数。

见证用 `accesses` 中的索引标识 store 读取及后续写入。两个操作数的 `translated_must` 和
`translated_may` 都使用 Vec 绝对字节坐标。`raw_must` 和 `raw_may` 分别是相应界限的交集。
`first_must` 排除先前写入可能触及的字节，`first_may` 排除先前写入必定触及的字节。
同一写入可能是某些字节的首次写入，而其余字节已被别的写入覆盖。异步读取的完成情况独立判定。
全流水线 barrier 必须在所覆盖的每条路径上、两个端点之间执行，才能证明读取完成。
`local_data_flow` 用访问索引对记录从填充到 store 的 SSA 数据依赖。

正向见证要求当前 worker 存在可达迭代。循环携带见证还要求步长为正、在循环中不变，且后继迭代
小于终止值。对于满足 `i < stop` 的有符号边界，`uint64(step) < uint64(stop) - uint64(i)`
将正步长与精确距离比较，避免有符号加法溢出。零次迭代没有见证，一次迭代仅有正向见证。
运行时边界下，只有视图不变性和访问效果已确认时才给出条件化见证。此诊断的范围是物理复用，
事件分配和等待数量由其他分析确定。

无法证明相关事实或达到预算时，报告将 `complete` 设为 false。预算为 32 个 Vec 根、64 次循环
操作数访问、每次访问 32 个区间、256 个见证以及 4,096 次区间操作。相邻的密集行合并成一个区间。
未知上界与已知空界限含义不同。

`directional_proofs` 分别验证旧访问与新写入涉及的字节。分析以访问边界拆分相对于分配基址的
常量区间。只有在执行到达后一访问、它覆盖对应字节且有完成证据时，才能由它覆盖前一访问。
初始写入检查包含每条建模路径上对候选字节的首次访问，也包含绕过候选写入的路径。后续的部分
访问或未分类访问可以保留该根的初始写入证明，但阻止它作为下一次交接的来源。标量写入定义一个
lane，其余 lane 从输入继承。

方向性分析最多支持合计 16 层的分支与循环嵌套。超过该深度时，分析报告 `control_depth_limit`，并使用原有的放置规则。

有界分析支持布尔输入条件和常量归纳变量值。计数循环体内无条件的正向交接可以以进入该循环体
为前提。循环反向交接需要两次可执行的连续迭代。未知控制流、不支持的访问效果和分析上限均明确
报告为未解决。匹配的全流水线 barrier 可以证明到达它的路径上的完成。经由索引、谓词或 yield
值的 SSA 流，以及同一 GM 窗口上的 RAW，作为独立证据报告。上述事实来自放置前的 Tile IR。

在 A2/A3 的 Tile 路径上，方向性证明可为精确的末端 MTE3 store 与首次 V 写入添加一项
整分配偏好。该写入来自字面值填充或密集 FP32 标量乘法。两个区间都必须覆盖各自的分配。源根上的访问必须
已分类，区间精确且 issue pipe 已知。目的根的后续部分访问不影响已证明的首次写入。
乘法的输入值必须在 store 之前定义，且 tile 存储在乘法之前未被修改。不同的 GM 参数
不能据此证明读取独立于 store。
在候选路径上确保 store 完成的全流水线 barrier、未建模的手动同步、声明或外部根以及硬分离
都会阻止新增偏好。此正向规则跳过含可能重复执行循环的函数，因为移动一个分配也可能改变与
其他分配的循环携带复用。报告仍会提供循环交接见证。已有的 store 到 load 偏好保留其 GM
别名检查。

同一规则也可为普通 store 读取的静态、块对齐、连续 Vec 切片添加成对字节窗口偏好。
新写入仍覆盖其整块分配。两个半开区间分别相对于各自的分配基址。同一基址下，旧切片
`[64,96)` 和新写入 `[0,32)` 不产生代价。将新基址移动 64 字节即可使物理窗口重叠。
同一分配对的多个候选窗口只要有一个重叠，就产生一单位代价。重复视图不增加代价，
已有整分配偏好覆盖该分配对。带行距的访问、运行时偏移及未建模的所有权仍无法验证。

顺序来自 chain-cover 可达性索引，而不是逐语句的传递前驱集合。每个抽象 resource 被建模
为一条按完成顺序排列的 issue chain，因此把该 chain 顺序加入语句依赖边后，这些 resource
构成 happens-before 顺序的一个 chain cover，每条语句一个 vector clock 即可通过读取单个
分量回答顺序查询。组合这两类边正是完成模型已有的假设：若两个访问在同一 resource 上有序，
且数据依赖把第二个排在第三个之前，则第一个也排在第三个之前。

显式 pair 模型是 output-sensitive 的：对于一个 InCore 函数内的 `B` 个可复用 buffer，
一个 kernel 最坏可包含 `Theta(B^2)` 个生命周期冲突或候选 penalty pair，任何 pair 枚举
都不可能比它必须报告的 pair 更省。识别本身对 IR 不是二次的：在 resource 数量固定时，
顺序索引耗费 `O(V + E)` 乘以控制嵌套深度（用于按区域构造依赖图），pair 由按 resource
建索引的生命周期 sweep 枚举。该 sweep 只检查那些已经共享 memory space、生命周期兼容且
提供两个不同 resource 的 pair，因此在没有跨 resource 复用的 kernel 上几乎不检查任何 pair，
而 all-pairs 扫描仍需付出 `Theta(B^2)`。被检查的数量不等于被报告的数量：一个被检查的 pair
仍可能因 separation、同一算子或控制路径互斥而被拒绝。每个 allocation 的 completion frontier
按 (resource, 控制路径, 字节范围) 各取一个代表做两两比较。固定数量的 canonical 放置顺序需要
最坏 `O(B^3)` 时间和 `O(B^2)` 空间：每个 buffer 可尝试 `O(B)` 个偏移，而 first-fit
硬区间检查或 same-base-or-disjoint 可行性检查在每个偏移上可能扫描 `O(B)` 个邻居。
软代价的边界 sweep 不会消除这些可行性扫描。一般求解器输入若有 `W` 个配对窗口，
每种构造式顺序还需要最多 `O(W (B + log(B + W)))` 时间和 `O(W)` 空间处理窗口边界和
相应候选。生产识别器限制每个分配对的候选窗口数量。
若所有构造式顺序都失败，一个仅检查可行性的精确
fallback 会在固定的 100,000 个候选放置工作预算内枚举对齐放置。这是显式选择的 `DSA_RP`
planner 对通用 pass 复杂度策略的已记录例外；其范围限于单个函数，使用固定数量的构造式 restart，
并对原本可能呈指数复杂度的 fallback 设置明确上界。显式选择的旧版 `PYPTO` planner 仍使用顺序分配路径。

Canonical greedy 尝试偏移 `0`、预留范围末尾，以及已放置的硬约束邻居或整分配软约束邻居
的对齐顶部。每个配对窗口在已放置邻居固定后定义一段产生成本的候选基址。求解器对每项偏好
取这些区间的并集，并将对齐后的起点和终点加入候选。边界扫描与最终目标函数采用同一半开
区间相交规则。
每个 buffer 先选择增量惩罚最低的候选，再选最低地址。它评估多种确定性顺序，并保留
一个可行的、惩罚盲的 first-fit 放置作为 incumbent。写回前由独立 validator
检查最终放置。若没有构造式顺序找到放置，精确 fallback 会返回可行见证、证明不存在放置，
或报告固定搜索预算已耗尽。预算耗尽会被单独诊断，不会被报告为内存不足。

流水线意图采用先硬后软策略：

1. 先在所有请求的跨 stage 分离均为硬约束时运行 canonical greedy 及其有界精确 fallback。
2. 若严格问题被证明无法放置，或精确 fallback 到达工作预算，则仅放宽唯一硬理由为
   流水线意图的 pair，把它们改为单位复用惩罚后再次搜索。
3. 若最终放置重叠了放宽的 pair，发出 `PH-DSA-001` 性能诊断。所有语义与目标
   hazard 分离始终保持为硬约束。若放宽后的精确搜索证明无解，则报告编译期 OOM/no-fit。
   若它先到达固定工作预算，则报告搜索耗尽，而不声称容量不足。

在 A2/A3 Tile IR 中，如果循环包含一组受相同条件保护的归约 stage，放宽流水线约束时，同一分支首个输入 DMA 与最后一个 row_sum 临时缓冲区的复用代价额外增加一个单位，以计入跨迭代复用。对于分段写回，若两个相邻的 BF16 输出段覆盖同一 stage 的 INT32 加载列范围，且起始行和有效高度一致，则加载缓冲区与较窄尾段的转换结果之间增加单位复用代价。两种代价均作用于分配根的重叠。

在 A2/A3 Tile IR 上，DSA-RP 可对双级 INT8 矩阵流水线的可行放置进行优化。每级加载
一个 256 × 512 的权重和一个 16、32 或 64 行的激活。融合流水线的每级也可以加载
两个共享同一 16 行激活的 128 × 512 权重。两种模式每级均加载 128 KiB 权重。
转置后的权重经 Right 提取后用于矩阵乘累加。
即使两个权重的地址范围互不重叠，并行读取和重新加载 MAT 时仍可能发生竞争。对于这种模式，
规划器倾向于减少两个权重的对应字节位于 512 KiB MAT 同一 256 KiB 半区的数量。
这一经验偏好不依赖具体的物理存储体编号。

对于 BF16，此偏好也适用于重复执行的单个投影，包含两个 128 × 256 的激活和两个
256 × 256 的权重。权重直接参与归约。规划器检查连续的 FP32 累加链，并确认深度为
32 的提取操作在 Left 和 Right 中各有四个独立槽位。多个投影共享这些槽位时，后端可能
在每一级结束时等待计算完成，从而限制移动权重的收益，因此不匹配这种模式。

循环后可紧接一个未配对的末尾 K 分块。它必须加载相同的输入并延续归约。规划器可以将
末尾激活放在 384 KiB 处，避开配对分块的地址范围，同时保留末尾权重的地址。
这样后端就有机会将等待推迟到末尾权重加载之前。

另一种 BF16 模式的每一级都加载一个 256 × 256 激活和一个 128 × 256 权重。
权重通过同一分配根上的转置视图参与归约。两级按相同顺序复用两个 32 KiB 的 Left 槽位，
并使用四个独立的 16 KiB Right 槽位。此时评分同时统计激活和权重的同半区字节数。
规划器尝试将每一级的激活及紧随其后的权重放在同一半区，两级分处不同半区。
这种放置可将 MAT 峰值从 384 KiB 提高至 448 KiB。

常规求解后，规划器最多尝试四种联合放置，同时移动两组权重及对应的激活根，所有视图随根移动。
每种候选都必须通过原有解验证，并在其他内存池需要回退时仍保持 MAT 流水级分离。
依次比较复用代价、同半区字节数、末尾激活与配对操作数是否重叠以及峰值内存，
相同时保留原解。模式不匹配、MAT 有未识别的缓冲区或
预留前缀、权重对已分处不同半区时均保留原放置。该过程不插入同步，也不改变操作顺序。

另一条 A2/A3 Tile 规则识别流水线循环剥离后的四个独立 FP32 累加归约。
前两个结果不拆分，直接推送至 AIV。后两个归约分别使用从 AIV 弹出的操作数，
并按偏移顺序分两次写回各自结果的前后两半。中间两个归约必须位于仅执行一次的顺序循环中。
若四者属于同一流水级、首次迭代由 MAD 初始化且生命期依次相互分离，
规划器对每一对相邻累加根的地址重叠计一个单位的代价。非相邻结果仍可复用同一地址。
此规则保留原有循环结构、查询缓冲区和 AIV 临时存储。

> **工具链要求：** `DSA_RP` 依赖 ptoas InsertSync 识别不同分配根之间的物理范围
> 重叠。应使用包含 tile-native 内存规划器及其跨根本地范围重叠分析的现代 ptoas
>（PTOAS PR #913 及后续修复）。仅比较分配根身份、而不比较规划后物理范围的旧版本
> 与 DSA-RP 放置不兼容。

模型、recognizer、求解、验证和写回全部在进程内完成。`DSA_RP` 不提供问题导出、
放置 replay、参考放置或 profiling 接口。



A2/A3 Tile 识别器还会分析有界顺序循环中两个可行迭代之间的交接。它通过匹配的 `tile.set_validshape` 和 cast 追踪稠密的 BF16 或 FP32 存储源，并识别下一迭代首次完整加载或独立的常量填充。每对不同分配根在实际字节窗口重叠时产生一个单位的软代价。对于加载，必须证明所有已知调用点的 GM 输入与上一次存储目标互不重叠。该 pass 在原始程序中追踪新分配的张量和转发实参，在各函数间共享按需构建的调用索引。无法证明的绑定、非完整 tile、软件流水循环不满足条件。仅凭独立函数的不同形参无法证明存储不重叠。

在 DeepSeek V4.1 的 256 × 1024 `vision_rmsnorm` 中，调用方为输出中间结果新分配张量，因此可证明 BF16 写回与下轮输入加载的 GM 区域互不重叠。在同一张 Ascend 910B2 卡上，旧版与新版 DSA-RP 的平均内核耗时分别为 8.234 和 7.116 µs。四次 TaskQueue 预约均采用平衡轮换，每个可执行文件分别注册两次，每次注册预热 20 次、测量 100 次。配对变化为 −13.61%（95% 区间 −14.21% 至 −12.99%），两个同一文件重复对照的区间均在 ±1% 内。两个种子下，两版本输出一致，且均通过参考值校验。

`python -m pypto.tools.dsa_catalogue` 可检查分配前序列化 IR 的存储与向量、向量与输入、存储与加载、旋转分段、动态存储、归约临时空间、语义别名和同根复用八类模式。`production_edges` 使用与实际分配相同的调用方信息。单对解释标识 `dynamic_store` 边，并按需记录函数级接受和拒绝原因。

### 顺序 `PYPTO` 策略

- 每个内存空间有独立的地址空间；如果该空间前面已有 `system.reserve_buffer` 保留窗口，则 tile 会从该窗口之后开始分配
- 地址 32 字节对齐：`next_addr = align32(current_addr + size)`
- MemRef 按名称排序以确保确定性的分配顺序
- DDR MemRef 被跳过（地址由外部管理）

**视图 MemRef（切片）共享同一个 slot**：

共享同一 `base_` Ptr 的 MemRef（根分配加上其 `tile.slice` 视图）会被放入同一个 slot，slot 大小取最大成员的大小，因为每个视图在物理上都是父分配的别名。每个成员保留其在 slot 内的相对偏移：`new_addr = slot_base + member.byte_offset`（即 InitMemRef 计算出的相对偏移）。根位于 `slot_base`；第 `k` 行的视图位于 `slot_base + k * row_stride`。这对于那些视图偏移不会在 codegen 阶段重新推导的链尤为重要——例如对 `tile.slice` 做 `tile.reshape` 不会发出 `pto.subview`，其 `pto.alloc_tile addr` 直接从该 MemRef 偏移读取。

符号（symbolic）相对偏移绝不会被丢弃。当视图的切片偏移是一个标量 Var 时会出现这种偏移——在 `if`、循环或 `pl.spmd` 体内绑定的常量（Simplify 不会在嵌套作用域中替换它），或真正的运行时行号——声明分配的运行时 slot 索引同样如此。若将其折叠为 `slot_base`，对该切片做 reshape 就会读到父分配的前几行。本 pass 先把所有仅被赋值一次且值为常量的标量 Var 代入偏移，使常量行号得到常量地址；这一步是必需的，因为之后的最终 Simplify 会把该常量代入语句并删除其绑定，却不会重写 MemRef 偏移。仍引用运行时值的偏移则成为表达式 `slot_base + member.byte_offset`，由 codegen 降级为 tile 的运行时地址赋值。两种规划器（`PYPTO` 与 `DSA_RP`）都通过 `MakeAbsoluteMemRefAddress` 构造该地址。

后端可以通过 `Backend::CreateMemoryAllocatorPolicy()` 提供自定义 `MemoryAllocatorPolicy` 来覆盖上述默认行为。详见下方[分配策略](#分配策略)章节。

## 示例

### 之前（所选复用分析之后）

```python
# SeqStmts [
mem_vec_0: Ptr = tile.alloc(Vec, 16384)
mem_vec_1: Ptr = tile.alloc(Vec, 16384)
tile_a: Tile[[64, 64], FP32, MemRef(mem_vec_0, -1, 16384)] = tile.load(...)
tile_b: Tile[[64, 64], FP32, MemRef(mem_vec_1, -1, 16384)] = tile.add(tile_a, ...)
# ]
```

### 之后（地址已分配）

```python
# SeqStmts [
mem_vec_0: Ptr = tile.alloc(Vec, 16384)  # 声明保持不变
mem_vec_1: Ptr = tile.alloc(Vec, 16384)  # 声明保持不变
tile_a: Tile[[64, 64], FP32, MemRef(mem_vec_0, 0, 16384)] = tile.load(...)
tile_b: Tile[[64, 64], FP32, MemRef(mem_vec_1, 16384, 16384)] = tile.add(tile_a, ...)
# ]
```

### 多内存空间

```python
# Before:
mem_vec_0: Ptr = tile.alloc(Vec, 2048)
mem_left_1: Ptr = tile.alloc(Left, 2048)
mem_right_2: Ptr = tile.alloc(Right, 2048)
mem_acc_3: Ptr = tile.alloc(Acc, 2048)

# After (each space starts from addr=0):
tile_vec: Tile[..., MemRef(mem_vec_0, 0, 2048)] = ...
tile_left: Tile[..., MemRef(mem_left_1, 0, 2048)] = ...
tile_right: Tile[..., MemRef(mem_right_2, 0, 2048)] = ...
tile_acc: Tile[..., MemRef(mem_acc_3, 0, 2048)] = ...
```

## 实现

**头文件**：`include/pypto/ir/transforms/passes.h`

```cpp
Pass AllocateMemoryAddr();
```

**实现文件**：`src/ir/transforms/allocate_memory_addr_pass.cpp`

- `MemRefCollectorVisitor` 从 TileType 变量中收集唯一的 MemRef
- `AllocateMemoryAddresses` 使用 `MemoryAllocatorPolicy` 在每个内存空间内分配顺序对齐的地址
- `dsa_adapter::BuildDsaAllocationPlan` 在
  `src/ir/transforms/dsa/allocation_plan.cpp` 中推导保守生命周期和强制 separation
- `dsa_adapter::BuildProblem` 构建精简的进程内 DSA-RP 模型
- `dsa::CanonicalGreedySolver` 搜索满足容量的放置，
  `dsa::ValidateSolution` 独立验证结果
- `MemRefUpdateMutator` 在一次遍历中更新变量与表达式类型中的 MemRef，并改写已解析的
  `system.reserve_buffer` base；`tile.alloc` 保持为指针与大小声明

**Python 绑定**：`python/bindings/modules/passes.cpp`

```cpp
passes.def("allocate_memory_addr", &pass::AllocateMemoryAddr,
           "Allocates real memory addresses for existing alloc operations.");
```

**测试**：
`tests/ut/ir/transforms/test_allocate_memory_addr_pass.py`、
`tests/ut/ir/transforms/test_dsa_reuse_penalty_recognizer.py` 和
`tests/ut/cpp/dsa_reuse_penalty_solver_test.cpp`

- 测试 32 字节对齐的地址分配
- 测试多 MemRef 分配
- 测试空函数（无 Tile）
- 测试 alloc 语句被前置到函数体顶层 `SeqStmts`
- 测试 MemRef 去重的原始指针唯一性
- 测试无后端配置时的默认策略行为
- 测试容量诊断会归因跨核流水 ring 预留的字节数（见下文）
- 测试 DSA-RP 几何、容量、硬约束、惩罚激活、确定性 canonical-greedy 放置、
  以及独立验证
- 直接测试 solver 之前的精确 recognizer edge 集合，并测试最终放置几何
- 刻画 canonical-greedy `kNoFit` 只是有界搜索结果，而不是不可行性证明

## 分配策略

该 Pass 将放置决策委托给 `MemoryAllocatorPolicy` 接口 (`include/pypto/ir/memory_allocator_policy.h`)，使分配策略可扩展而无需修改 Pass 本身。

### 接口

```cpp
class MemoryAllocatorPolicy {
 public:
  virtual ~MemoryAllocatorPolicy() = default;
  virtual bool ShouldAllocate(MemorySpace space) const = 0;
  virtual uint64_t AlignAddress(uint64_t addr, MemorySpace space) const = 0;
  virtual void OrderMemRefs(std::vector<MemRefPtr>& refs) const = 0;
};
```

| 方法 | 用途 | 默认行为 |
| ---- | ---- | -------- |
| `ShouldAllocate` | 过滤哪些内存空间需要分配地址 | 跳过 DDR；分配所有片上空间 |
| `AlignAddress` | 对给定空间的原始地址进行对齐 | 32 字节对齐 |
| `OrderMemRefs` | 在分配前对空间内的 MemRef 排序 | 按 `MemRef::name_hint_` 升序 |

### 默认策略

`DefaultMemoryAllocatorPolicy` 保留了原始硬编码行为（跳过 DDR、32 字节对齐、按名称排序）。

### 后端覆盖

当后端已配置（`BackendConfig::IsConfigured()`）时，Pass 调用 `Backend::CreateMemoryAllocatorPolicy()` 获取策略。默认的 `Backend` 实现返回 `DefaultMemoryAllocatorPolicy`。自定义后端可以覆盖此虚方法以提供不同的对齐规则、排序策略或空间过滤：

```cpp
class MyBackend : public Backend {
 public:
  MemoryAllocatorPolicyPtr CreateMemoryAllocatorPolicy() const override {
    return std::make_unique<MyCustomPolicy>();
  }
};
```

当未配置后端时（例如在单元测试中），Pass 会自动回退到 `DefaultMemoryAllocatorPolicy`。

## 容量校验

容量检查存在于两处：`AllocateMemoryAddresses` 自身的 in-pass `CHECK`（它掌握唯一精确的 footprint——会计入已声明分配中未绑定的 slot，且不依赖每个 tile 地址都是常量），以及 `AllocatedMemoryAddr` 属性校验器（按内存空间跟踪高水位 `addr + size`）。两者都与 `Backend::GetMemSize(space)` 比较，且都会输出下面这段说明——具体命中哪一个取决于配置，因此该措辞是共享的（`ReservedBytesNote`），而非只写在其中一处。

由于 `system.reserve_buffer` 预留的是一段前导窗口、其后所有 tile 才依次分配，这些字节会计入高水位，但它们**不是** MemRef——在作者能查看的逐 tile 账目中完全不可见。因此当溢出的空间正是为某个 reserve buffer 付费的那个空间时，诊断会显式指出这段窗口。它表述为分配**下界**（`reserved_end_by_space`，即 tile 被放置于其上的对齐后最大末地址），而非“这些 buffer 占用的字节数”：显式指定 base 的 buffer 或对齐空隙都会让下界超过各 buffer 大小之和，而计入本次溢出的正是这个下界。

```text
Function 'qk_pv_aic': Mat buffer usage (1064960 bytes) exceeds platform limit (524288 bytes).
The first 1048576 bytes of that space are reserved by system.reserve_buffer, so tiles
are allocated above them — this is the cross-core pipe ring. Lower its depth with
optimizations=[pl.cross_core_slot(slot_num=N)] on the enclosing pl.at(...), or shrink the
tile that crosses the cube/vector boundary
```

该 ring 大小为 `slot_size x slot_num` 字节，由 `BuildAutomaticPipeSetup`（`src/ir/transforms/utils/cross_core_pipe.cpp`）构建——`slot_size` 是消费方弹出的**完整** tile，`slot_num` 默认取 `kDefaultAutoPipeSlotNum`（每个方向均为 2）。该策略数值刻意不写入诊断信息以免过期；信息中报告的字节数直接取自分配器用作下界的同一个 `ResolveReserveBufferBases` 结果。该 ring 位于**消费侧**核的内存中——V2C（`pl.aic_gather`）为 Mat/L1，C2V（`pl.aiv_shard`）为 Vec/UB——因此该提示只会针对 `GetReserveBufferMemorySpace` 为该函数映射到的空间发出。有两处刻意做了限定：若某函数的 reserve buffer 在 Mat 而溢出发生在 Vec，则只给出基础信息；而 `pl.cross_core_slot` 这条修复建议仅在该 buffer 确实是流水 ring 时才追加。这是**精确**名称匹配而非后缀判断：会用本函数自身的 kernel 名重新调用 `BuildPipeBufferName`（`<kernel>_aic` / `<kernel>_aiv` -> `<kernel>_v2c_slot_buffer`），因为 `pl.reserve_buffer` 接受任意名称，手写的 `scratch_v2c_slot_buffer` 不应被指向一个无法调整它的旋钮。手写的 `pl.reserve_buffer` 仍会得到字节归因，但不会被指向一个无法缩小它的旋钮。

ring 深度刻意**不**自动收缩以适配容量：深度就是跨核流水的深度，静默调小会把一个显式的编译错误变成一次无声的吞吐回退。
