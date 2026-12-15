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
  handoff，则加入**带权软边**。
- 对分阶段的 MAT 传输，可选用相对地址偏好。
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
**minimal initial-write frontier**，而不是每个 resource 只保留一个访问。只有当有序的后续访问确实执行时，才能移除先前的终止访问。
若只有 `if` 的一个分支用向量指令读取 DMA 加载的值，绕过该分支时，加载仍是终止访问。
对于较小的前沿，识别器记录每个终止访问在哪些分支上被取代，并在汇合处合并互补分支，
再判断后续写入是否可走绕过路径。若中间存在提前退出，即使互补分支都读取了该值，也保留先前的终止访问。若终止项超过 32 个，则保留保守的并集。

值依赖可以证明可达性。跨资源的完成顺序需要物理依赖，例如后续指令读取前序指令产出的
Tile 数据。仅使用描述符时，先前访问仍可能尚未完成。普通 GM 写回和重新加载的存储起点、
数据类型及非空窗口精确匹配时，可以传递完成顺序。通过返回的张量或原始目标张量重新加载
时，使用相同的判定条件。空窗口、部分重叠及无法证明的窗口均不能确认写回已经完成。

反向整缓冲区交接需要一个可能再次执行的共享循环。零次循环中的访问不可达。
单次循环自身无法承载交接，但外层可重复循环仍可承载。次数未知时保留可能的软惩罚。

当较早分配的某个 maximal access 与较晚分配的某个首次写入使用**两个不同的抽象
resource**，且两个分配的访问集合完整、已分类、覆盖整个分配，并且首次写入已验证时，
该 pair 会被晋升。相同 resource、部分 view、结构有歧义以及访问不完整的情形不加惩罚；
已因正确性或流水线意图分离的 pair 同样不加惩罚。同一算子的两个端点属于该算子契约的
原地别名问题，而不是可选复用，交由上面的 same-base-or-disjoint 关系处理。

访问由与目标无关的 route 标识，即其源和目标 memory class，它指明必须完成的引擎类别。
当前 backend 提供算子的下发流水线（issue pipe）。无法分类的访问会使其所在的分配不满足
识别条件。传输使用 Scaling 等不受支持的 memory class 时，整个访问 route 均保持未分类。
其分配仍参与生命周期和容量的硬约束检查。recognizer 不调用也不模拟 ptoas。

Tile 降低路径还识别带静态显式 ND 分区的普通 Vec 到 GM `tile.store`。它证明该分区按行优先
顺序读取整个本地分配，且传输长度由完整 DMA 块组成。紧密连续的 reshape 和保持物理字节
顺序的重解释视图可以提供这一证明。部分传输、带行间距的视图、打包传输、原子存储和
FIXPIPE 传输不满足条件。这类 MTE3 末次读取可以与同一分支和循环上下文中随后精确写入
整个分配的 MTE2 加载形成复用惩罚。从 store 的结果重新加载，或从已知具有相同 GM 基址的
张量加载，都不能作为这项新增惩罚的依据。这样的 GM 依赖可能在任何本地放置下都需要排序。
这项证明对每对分配计一个单位的代价。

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
如果已证明 gather 完整写入结果，该结果还可供显式 ND store 使用。
此时仍须有独立的整块加载才能证明交接。部分有效的 gather、原子存储或从存储结果重新加载都不满足条件。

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
每条路径最多检查 32 条调用边。缓存按各次查询的剩余深度复用结果，递归环会使关系保持未知。
只有调用方证据覆盖所有尚未完成的 GM 加载，才能通过 GM 检查。
FIX 之前的全流水线 barrier 也可证明先前的输入加载已完成。

在 A2/A3 Tile 路径上，DSA-RP 可为末端分块 FIX 读取和独立的 MAD 添加一项
`accumulator_fix` 偏好。该 MAD 必须首次初始化整个目标 Acc 分配。偏好使用 FIX 读取与
MAD 写入的精确成对字节窗口，已有的整分配偏好优先。见证标记 FIX 输入和 MAD 写入，
也支持在定次顺序循环中首次执行初始化的 MAD。规划器分别检查 FIX 完成状态和 GM
数据依赖，并仅在 FIX 可能尚未完成时计费。部分写入、MAD 需要累加器原值
（`accumulates_live_value`）、控制流未确定或发射依赖未确定时，均无法建立新增偏好。
补充搜索最多处理 128 个候选对，并在程序范围内共享按需构建的调用方存储索引。

操作数的可选字段 `physical_footprint` 给出 A2/A3 Tile 路径上普通 Vec 到 ND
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

Ascend 后端针对每个 Tile 操作数检查操作、操作数位置、读写阶段、数据类型和发射流水线。
普通 DMA、常量填充和跨行存储分别有各自的适用条件。DSA 随后解析视图，检查有效范围、
对齐方式和分配大小，并以分配基址为原点，用紧凑的行描述表示必定访问和可能访问的字节范围。
放置分析和诊断使用同一组界限。额外的证明（如从切片执行 gather 所得结果的物理范围）
可以补充诊断信息，且不会改变放置决策。

普通 store 降低为 `pto.partition_view` 和 `pto.tstore`。分析要求二维 ND 目的张量、静态源范围、
已验证的本地分配和对齐的源几何。分析使用继承的物理行距组合嵌套子视图的偏移，并验证切片尺寸和
显式指定的有效范围是否与推导结果一致。InitMemRef 可能根据中间视图的逻辑宽度标注嵌套切片，
而原生子视图保留物理行距。遇到符号化或
相互冲突的有效范围更新、不明确的存储归属、不支持的布局或目标，以及描述符限制时，
`reason` 会说明无法给出界限的原因。诊断以紧凑形式表示各行。
当 store 的起始偏移、行距和有效行宽均为 32 字节的整数倍时，每次 burst 读取完整的 UB 块，
并跳过下一行之前的间隙。此时读取上下界一致，放置分析可以使用这些精确的行区间。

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
都会阻止新增偏好。方向性规则依据各分配的实际循环作用域进行判断。
函数中其他位置的顺序循环不会影响直线代码中的分配对。每个分配的所有访问必须处于同一循环作用域，
两个端点的外层循环必须一致。迭代次数未知、作用域混合或包含软件流水线成员时，不能建立方向性证据。
已有的 store 到 load 偏好保留其 GM 别名检查。

循环携带方向性规则可对同一个定次顺序循环中相邻两次迭代之间的交接计费。交接
从精确的末端 Vec store 指向独立的整分配字面值填充。谓词可证明 store 与填充在不同
迭代中执行，即使 store 在循环体中排在填充之前。分析检查填充是否首次定义相应字节，
并确认在 store 所在迭代结束前这些字节没有其他访问。分析还检查 store 是否可能尚未
完成，以及下次迭代的填充之前是否没有其他访问触及 store 的终端字节。两者之间实际
执行的全流水线 barrier 会确保 store 完成。迭代次数未知、谓词或屏障未能解析、或操作
属于软件流水线时，无法建立该证明。激活记录包含 store 和填充的访问位置、跨越的
循环以及 `next_iteration`。两个方向的字节窗口可以共同构成单位代价的候选窗口。
每个函数的循环携带分析有独立预算，单根访问次数的平方和上限为 65,536，
跨根访问次数的乘积和上限为 1,048,576。

同一规则也可为普通 store 读取的静态、块对齐、连续 Vec 切片添加成对字节窗口偏好。
新写入仍覆盖其整块分配。两个半开区间分别相对于各自的分配基址。同一基址下，旧切片
`[64,96)` 和新写入 `[0,32)` 不产生代价。将新基址移动 64 字节即可使物理窗口重叠。
同一分配对的多个候选窗口只要有一个重叠，就产生一单位代价。重复视图不增加代价，
已有整分配偏好覆盖该分配对。

对于具有精确行区间的普通 A2/A3 Tile store，分析将相邻行合并为一个区间。分离的行
保留同一 store 的访问标识，每行贡献一个窗口。后续有序访问可能将终端区间拆分为多个
剩余窗口。例如，在 256 字节的分配中，四行读取的行距为 64 字节，每行读取 32 字节，
因此可以在偏移 32 处放置 32 字节的填充结果。方向分析对每个分配根最多处理 32 个
片段和其他访问（合计），对每个分配对最多处理 16 对 store 片段与写入，并允许 32 个
不同的激活窗口。超出限制时，分析会丢弃受影响的整个方向证明。填充字节的访问情况
不确定、本地几何参数为动态值或存储归属不明确时，无法证明精确的行区间。

例如，若一次 store 的行距为 64 字节，每行读取 32 字节，则 16 行和 17 行的读取界限均可精确计算。
如果后续只有一次完整写入，16 行满足配对预算，可以产生放置偏好。第 17 行使配对数超出预算。
此时诊断仍会给出精确的行区间，但规划器不会为该分配对生成方向性偏好。

代价模型根据实际访问字节的重叠情况计费。同步插入仍可能依赖整个 Tile 的范围。
在上述四行示例中，使用 PTOAS 0.80 的 A2 同步插入时，将填充的偏移从 0 改为 32，
`tile.slice` 版本的一个 MTE3 到 V 的 set/wait 对变为向量屏障，而
`tile.set_validshape` 版本仍保留该同步对。因此重叠代价为零并不保证延迟降低。

顺序来自 chain-cover 可达性索引，而不是逐语句的传递前驱集合。每个抽象 resource 被建模
为一条按完成顺序排列的 issue chain，因此把该 chain 顺序加入语句依赖边后，这些 resource
构成 happens-before 顺序的一个 chain cover，每条语句一个 vector clock 即可通过读取单个
分量回答顺序查询。组合这两类边正是完成模型已有的假设：若两个访问在同一 resource 上有序，
且数据依赖把第二个排在第三个之前，则第一个也排在第三个之前。

显式 pair 模型是 output-sensitive 的：对于一个 InCore 函数内的 `B` 个可复用 buffer，
一个 kernel 最坏可包含 `Theta(B^2)` 个生命周期冲突或候选 penalty pair，任何 pair 枚举
都不可能比它必须报告的 pair 更省。在 resource 数量固定时，
顺序索引耗费 `O(V + E)` 乘以控制嵌套深度（用于按区域构造依赖图）。
在每个 memory space 内，生命周期扫描按 resource 建立索引，选出满足
`last_use_point <= def_point` 的跨 resource 候选对。两者相等时，识别器会检查实际读写区间，
排除区间重叠的候选对。强制分离、同一算子或控制路径互斥也可能排除候选对。
构建初始写入前沿时，可能需要对同一 allocation 的所有访问做两两比较。
检查一对候选 allocation 时，两个方向都可能逐一比较终止访问与初始访问。固定数量的 canonical 放置顺序需要
最坏 `O(B^3)` 时间和 `O(B^2)` 空间：每个 buffer 可尝试 `O(B)` 个偏移，而 first-fit
硬区间检查或 same-base-or-disjoint 可行性检查在每个偏移上可能扫描 `O(B)` 个邻居。
软代价的边界 sweep 不会消除这些可行性扫描。一般求解器输入若有 `W` 个配对窗口，
每种构造式顺序还需要最多 `O(W (B + log(B + W)))` 时间和 `O(W)` 空间处理窗口边界和
相应候选。生产识别器限制每个分配对的候选窗口数量。
若所有构造式顺序都失败，一个仅检查可行性的精确
fallback 会在固定的 100,000 个候选放置工作预算内枚举对齐放置。这是显式选择的 `DSA_RP`
planner 对通用 pass 复杂度策略的已记录例外；其范围限于单个函数，使用固定数量的构造式 restart，
并对原本可能呈指数复杂度的 fallback 设置明确上界。显式选择的旧版 `PYPTO` planner 仍使用顺序分配路径。

在 A2/A3 Tile IR 上，结构规则先确定操作数位置，再由共享的执行与完成分析判定是否计费。
零次迭代、不可达路径、已证明完成以及无法确定的条件交接均跳过。
循环内无条件交接以进入该循环为前提。
分析复用能证明路径可达的执行掩码。对于不同内层归约，分析使用条件所在的外层循环和布尔形参
取值，按词法分支缓存正面见证。执行索引的剩余预算还可检查该路径上同一个整数 `tensor.read`，
包括无损类型转换，并尝试比较中的字面值及其相邻整数。所有取值均须能由读取类型表示。对于按块
分配的条件，分析可选取一种可能的全宽启动配置，只考虑该配置下块循环中的实际访问。有限采样只
建立有条件的可达性。排除路径及判断屏障完成使用普通执行掩码。增加条件 Acc 权重须由这些掩码
证实存储条件可以独立变化。两个位置之间的屏障可能完成传输，循环携带交接也计入中间访问。
前向交接位置之间存在未建模的同步时，不增加新费用。

- `flattened_store_backedge` 沿 slice 和 reshape 追踪 cast 结果的连续前缀，
  将末次存储所读字节与下次迭代开始时的独立加载配对。遇到无法证明的 DMA
  即停止。输入和目标必须各自唯一对应一个完整的张量参数，且在所有调用点均须证明二者存储不相交。
- `right_refill` 识别共享 Left 操作数和 MAT 来源的新乘积，将 MAD 对 Right
  的最后一次读取与下一次 BF16 提取配对。仅当早先的 FIX 存储在已接受的重填链中
  两次 MAD 处均可能尚未完成时，`guarded_acc_store` 才将现有整根 Acc 交接权重提升为二。
  在同一次循环访问中，两次存储必须既可能同时执行，又各自可能单独执行。
  将等价条件拆成不同分支不会改变计费。嵌套归约的最后一次 MAD 必须直接产出供存储使用的循环结果。
  权重是启发式参数，不代表测得的停顿次数。
- `pipelined_acc_handoff` 在未拆分的推送及使用弹出操作数的归约数量平衡时，对相邻的新 FP32 代次计费。
  只有证明剥离区域仅执行一次时才跨越该区域。每个归约须在首次迭代初始化并产出最后一次 MAD 的结果。
  使用弹出操作数的归约中，所有 Left 提取都必须读取该弹出结果。连续物理视图须覆盖整个累加器。
  不相邻的代次仍可复用空间。

MAT 识别器复用访问分析收集的语句序列，沿加载和转置视图追踪到 Left、Right 提取及 MAD 链，
再按流水线标识、来源和物理传输量配对。受条件控制的加载必须有正面执行见证。
标量下标计算和无关 MAT 分配不决定是否匹配。仅凭传输量无法证明别名关系。
每组独立完成资格判定后才提供地址证据。若部分已完整识别的组未通过计费判定，符合条件的组
只有在 MAT 根不与其他组共享、有效生命周期范围互不相交，且跨组根没有分离或同基址或互不相交
约束时才提供地址证据。生命周期范围涵盖最早的根定义到最后一次根使用。消费端槽位标签在整个
函数中共享，因此 BF16 偏好只适用于单个组。适配器将区间证据映射到求解器缓冲区，无需为此
再次扫描内核。

A2/A3 的经验策略适用于未预留空间的 512 KiB MAT 池中两组分阶段传输。
支持每阶段总计 128 KiB 的转置 INT8 权重，以及符合已测消费端槽位模式的 64 和 128 KiB BF16 操作数。
求解器额外尝试一次按大小排序的贪心放置，加入 256 KiB 分界及可选的尾段避让边界。
每个候选解均检查消费端槽位共享模式和 MAT 阶段分离情况，包括因其他池而重试的情形。
该偏好可能增大 MAT 峰值。此经验分界不假定物理存储体映射。

可行解先最小化普通复用代价，再最大化位于分界两侧的对应字节数，再最小化未配对
的最后一次激活与重复阶段的重叠次数，最后最小化峰值总和与最大峰值。宽 BF16 同时
计入激活和权重。放置报告将 `address_guard_satisfied`、`separated_bytes`
和 `address_overlaps` 与复用边贡献分开记录。经验证的求解结果直接用于 MemRef 写回。

Canonical greedy 尝试偏移 `0`、预留范围末尾，以及已放置的硬约束邻居或整分配软约束邻居
的对齐顶部。每个配对窗口在已放置邻居固定后定义一段产生成本的候选基址。求解器对每项偏好
取这些区间的并集，并将对齐后的起点和终点加入候选。边界扫描与最终目标函数采用同一半开
区间相交规则。
普通顺序先选择增量惩罚最低的候选，再选最低地址。额外顺序在最低地址之前比较地址偏好。它评估多种确定性顺序，并保留
一个可行的、惩罚盲的 first-fit 放置作为 incumbent。若带惩罚的放置失败，求解器会忽略软代价，尝试原有顺序以及
仅按几何约束生成的顺序，并按原始惩罚计算所得放置的目标值。写回前由独立 validator
检查最终放置。若没有构造式顺序找到放置，精确 fallback 会返回可行见证、证明不存在放置，
或报告固定搜索预算已耗尽。预算耗尽会被单独诊断，不会被报告为内存不足。

流水线意图采用先硬后软策略：

1. 先在所有请求的跨 stage 分离均为硬约束时运行 canonical greedy 及其有界精确 fallback。
2. 若严格问题被证明无法放置，或精确 fallback 到达工作预算，则仅放宽唯一硬理由为
   流水线意图的 pair，把它们改为单位复用惩罚后再次搜索。
3. 若最终放置重叠了放宽的 pair，发出 `PH-DSA-001` 性能诊断。所有语义与目标
   hazard 分离始终保持为硬约束。若放宽后的精确搜索证明无解，则报告编译期 OOM/no-fit。
   若它先到达固定工作预算，则报告搜索耗尽，而不声称容量不足。

可选的放置诊断（placement diagnostic）记录同一次严格求解和可能的重试，区分允许放宽的流水线缓冲区对、
实际放宽的缓冲区对，以及最终地址触发的惩罚。例如，权重为 2 的已放宽缓冲区对若地址区间不相交，
则代价为 0。即使同一条边的多组配对窗口发生重叠，也只计一次权重。求解器用相同的规则计算目标值。
诊断使用分配区间编号标识缓冲区，避免循环展开后同名变量产生歧义。

在 A2/A3 Tile IR 中，如果循环包含一组受相同条件保护的归约 stage，放宽流水线约束时，同一分支首个输入 DMA 与最后一个 row_sum 临时缓冲区的复用代价额外增加一个单位，以计入跨迭代复用。首个加载的 GM 输入值必须在循环前定义，且无需等待上一次归约即可确定地址和有效范围。所执行分支上的 GM 写入可能通过别名传递到后继加载，因此只有对 GM 为只读的路径才会增加这一单位的代价。对于分段写回，若两个相邻的 BF16 输出段覆盖同一 stage 的 INT32 加载列范围，且起始行和有效高度一致，则加载缓冲区与较窄尾段的转换结果之间增加单位复用代价。两种代价均作用于分配根的重叠。

> **工具链要求：** `DSA_RP` 依赖 ptoas InsertSync 识别不同分配根之间的物理范围
> 重叠。应使用包含 tile-native 内存规划器及其跨根本地范围重叠分析的现代 ptoas
>（PTOAS PR #913 及后续修复）。仅比较分配根身份、而不比较规划后物理范围的旧版本
> 与 DSA-RP 放置不兼容。

模型、recognizer、求解、验证和写回全部在进程内完成。诊断为只读操作，分配器不接受外部放置或回放输入。

A2/A3 Tile 识别器还会分析有界顺序循环中两个可行迭代之间的交接。它通过匹配的 `tile.set_validshape` 和 cast 追踪稠密的 BF16 或 FP32 存储源，并识别下一迭代首次完整加载或独立的常量填充。每对不同分配根在实际字节窗口重叠时产生一个单位的软代价。对于加载，必须证明所有已知调用点的 GM 输入与上一次存储目标互不重叠。该 pass 在原始程序中追踪新分配的张量和转发实参，在各函数间共享按需构建的调用索引。无法证明的绑定、非完整 tile、软件流水循环不满足条件。仅凭独立函数的不同形参无法证明存储不重叠。

在 DeepSeek V4.1 的 256 × 1024 `vision_rmsnorm` 中，调用方为输出中间结果新分配张量，因此可证明 BF16 写回与下轮输入加载的 GM 区域互不重叠。在同一张 Ascend 910B2 卡上，旧版与新版 DSA-RP 的平均内核耗时分别为 8.234 和 7.116 µs。四次 TaskQueue 预约均采用平衡轮换，每个可执行文件分别注册两次，每次注册预热 20 次、测量 100 次。配对变化为 −13.61%（95% 区间 −14.21% 至 −12.99%），两个同一文件重复对照的区间均在 ±1% 内。两个种子下，两版本输出一致，且均通过参考值校验。

`python -m pypto.tools.dsa_catalogue` 可检查分配前序列化 IR 的存储与向量、向量与输入、存储与加载、旋转分段、动态存储、归约临时空间、语义别名和同根复用八类模式。`production_edges` 使用与实际分配相同的调用方信息。单对解释标识 `dynamic_store` 边，并按需记录函数级接受和拒绝原因。

添加 `--explain-placement` 或调用
`inspect_program(program, function_name, explain_placement=True)` 可查看 `placement` 记录。
请使用与编译时相同的分配前程序和后端。目录工具在检查时选择 DSA-RP，保留函数级的 PTOAS
委托设置，并保持输入 IR 不变。

- `production_edges` 仍列出求解前识别出的偏好。比较 `strict_attempt` 与 `relaxed_attempt`
  即可判断求解器是否进行了重试。
- 使用 `buffers` 中的分配区间编号关联最终偏移、硬分离约束和实际惩罚。每项惩罚记录初始权重与来源、
  实际权重及所选偏移对应的代价。成功求解时，各项代价的饱和和等于 `objective.reuse_cost`。
- `--offset` 仅计算指定缓冲区对在假设地址下的代价，不改变实际放置或目标值。
- `recognition_work` 统计当前函数索引式识别的工作量，排除额外的缓冲区对解释及求解器搜索。
  这些计数反映编译器工作量，不能用于预测设备延迟。
  计数包括过滤前的本地操作数访问、前沿比较、候选分配对、端点测试和有界分析的回退。
  控制索引还记录谓词表达式节点数（`guard_nodes`）、语句与迭代及布尔赋值的组合数
  （`execution_scenarios`）和屏障区间扩展次数（`fence_probes`）。谓词节点和场景计数包括缓存的结构见证。
  `directional_*` 计数记录缓存的末次访问状态、本地访问检查、迭代对与屏障查询和介入访问检查。
  `directional_budget_fallbacks` 统计因本地缓存或跨根扫描的工作量预留失败而跳过的根分配。
  候选对计数包括索引扫描去重后的分配对，以及分段存储和动态存储规则提交的候选对。
  若两个规则都提交同一对，工作量会计两次。复用代价由实际惩罚列表和所选地址决定。

跳过的函数、空分配和容量预检查失败均无求解记录。求解失败时保留实际状态。
这些情况下都没有可用的最终偏移、目标值或单项惩罚代价。

#### 离线激活计费

`pypto.tools.dsa_pricing` 评估严格生产边已采纳的代表性激活记录。调用者选择分配前函数和后端。
省略 `pairs` 时要求覆盖所有严格边。收集器先检查严格图，再批量解释至多 `pair_limit` 个分配对，默认值为 64。
如果请求的分配对没有生产见证，则报错。收集器不枚举其他可能的交接。

事件键包含末端和首次操作数的位置、迭代关系，以及已知的跨越循环编号。
`window_group` 标识同时未完成的一组片段。例如，第二次条件存储可能使首次存储的前半段完成。
绕过分支（完整区间）与执行分支（剩余半段）需要分别计数，未观测到的组填零。
同一组内带行间距的各行共用一个计数。事件键的指纹包含事件模式版本、分析语义版本、
序列化输入 IR、函数、后端和该组窗口。模式版本对应事件键与分组的编码，分析语义版本
对应每次激活及其计数的含义。评估器拒绝指纹不匹配的记录，包括无版本的旧事件键。
输入、目标或任一版本发生变化后，需重新采集事件键和计数。

字节窗口分别相对于两个
分配基址，按末端到首次操作数的顺序记录。如果任一候选窗口在给定偏移下重叠，该事件计一次调用者
提供的发生次数。不同事件的次数相加。评估器要求两个操作数都有偏移，并要求每个重叠事件都有次数。
循环迭代次数本身无法确定事件发生次数。

```python
from pypto.tools.dsa_catalogue import inspect_program
from pypto.tools.dsa_pricing import TimingModel, collect_pricing_events, evaluate_pricing

catalogue = collect_pricing_events(function, program, pairs=[(old_id, new_id)])
placement = inspect_program(program, function.name, explain_placement=True)["placement"]
offsets = placement["selected_offsets"]
assert offsets is not None
result = evaluate_pricing(
    catalogue,
    offsets,
    observed_counts,
    timing=TimingModel(operation_durations, mandatory_dependencies, forward_occurrences),
)
```

收集与放置使用同一个所属程序。调用者按收集到的事件键提供 `observed_counts`。
只计算频次分数时省略 `timing`。比较关键路径时，每个计时操作实例对应一个命名的 DAG
节点，并使用一致的时间单位。 `mandatory_dependencies` 列出具有先后顺序的操作对。
对于每个计费的正向事件，`forward_occurrences` 将事件键映射到从末端到首次操作数的不同
操作实例对。序列长度须等于观测次数。评估器先用必需依赖计算最长路径，再加入激活的正向约束
重新计算最长路径。差值使用输入的时长单位，不能据此估算设备性能。计时报告将激活的循环携带
事件标为未评分，这些事件的频次分数仍使用给定次数。

严格事件和实际生产目标覆盖不同的关系。采集的 `hc_head_rms` 包含六组严格事件，
在所选偏移下均不重叠。实际复用代价为 20，来自降级的流水级分离关系。
在 `placement["relaxations"]` 和 `placement["pipeline_turnovers"]` 中查看这些关系。
离线评估不会改变生产识别、放置或写回。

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

- `memref_collectors::CollectMemRefsWithSpace` 收集用于地址分配的唯一 MemRef 及其内存空间。
  在 PTO 代码生成阶段，`PrepareTileStorage` 将地址分配后的 Tile 存储信息记录到 `TileStoragePlan` 中。
- `AllocateMemoryAddresses` 使用 `MemoryAllocatorPolicy` 在每个内存空间内分配顺序对齐的地址
- `dsa_adapter::BuildDsaAllocationPlan` 在
  `src/ir/transforms/dsa/allocation_plan.cpp` 中推导保守生命周期和强制 separation
- `reuse_access::AccessAnalysis` 收集单个函数的操作数读写、物理字节范围和控制路径，
  在规则查询之前确定执行顺序。新增操作语义时修改 `reuse_access_contracts.cpp`，
  新增视图或字节范围证明时修改 `reuse_footprint.cpp`。
- 整块访问的能力区分一般复用和精确的前向传输。描述符可以影响顺序图而不读取实际数据。
  动态存储和分阶段存储匹配器共用分配索引、单槽 Vec 存储检查，以及同一区域内的类型转换和有效形状定义。
  动态规则还要在两次迭代中计算具体范围。
- `testing.explain_dsa_reuse_penalties_batch` 收集请求的根分配，每批只运行一次识别。
  结果保持请求顺序和每个分配对的局部操作数编号，所有条目共享该函数的生产边列表。
- `BuildFrontiers` 逐对检查候选前驱和后继，在统一的资源顺序下组合整块访问证明。
  原始写入无法证明与别名访问的顺序时，直接消费者仍可能提供证明，因此不能提前删除中间前驱。
  仅有普通访问的分配保留原顺序，避免其他分配上新证明的操作改变其端点。
  字节范围证据分别判定两个方向的访问，不能据此推断整个分配都被访问。
  标量控制参数不改变计算资源。只有元素读写会在 Tile 与标量之间传递数据。
  通过可选分支的依赖不能证明分支外的访问已经完成。无提前退出且包含两个分支时，
  每种资源只继承两个分支出口共同证明的完成信息。分支内重新加载时，必须确认使用了先前存储返回的
  GM 值且窗口一致，才能引入该依赖。无关的加载或绕过路径不能提供这一证明。
  整块和方向性分析共用访问完成顺序查询，方向性见证还需字节范围和执行路径的正面证据。条件未知时保留整块交接。
  有界分析若能证明没有共同执行路径，或所有共同路径均有全流水线屏障，则排除该交接。
  带条件的循环体可以在不相邻的两次迭代之间发生交接。即使两个端点在中间的迭代中
  均未执行，该次迭代中的全流水线屏障仍会使传输完成。
  控制索引按语句缓存确定执行与可能执行的掩码，最多处理四个布尔形参、八次迭代和
  32 个全流水线屏障的区间摘要。每个函数最多分析 65,536 个场景和 524,288 个谓词节点。
  控制索引优先分析屏障和前沿访问。若此阶段耗尽预算，缺失的掩码不能用于排除整块交接，
  且跳过方向性字节计费。结构操作使用剩余预算。若此阶段耗尽预算，已有前沿证据仍然有效，
  结构规则跳过缺失掩码的有条件执行位置。分配器在两种情况下都执行所有硬约束。
  若同一内存池内没有生命周期兼容的其他分配，则跳过该分配的前沿。
  其余分配按区间顺序预留工作量，取整块分析和方向分析可用的访问数中的较大值 `n`。
  每个分配最多 128 次访问，每个函数的 `n²` 之和最多 262,144，
  不同分配的访问数乘积之和最多 4,194,304。这些上限约束前沿扫描和候选展开。
  超出预算时跳过该分配的整个前沿，增加 `bounded_analysis_fallbacks`，
  保留所有硬约束和独立的结构规则。
- 同次和相邻迭代的方向性字节证明复用执行掩码。在枚举候选分配对之前，按迭代与布尔参数取值
  确定 store 片段的末次访问字节。可能执行的屏障会阻止正面证明。屏障区间和介入访问仍按候选
  交接的两个位置检查。按分配顺序预留每个函数最多 524,288 个单位的本地缓存工作量和
  8,388,608 个单位的跨根扫描工作量。预留失败时放弃该根分配的整个方向性证明。
- `EnumerateCandidates` 将索引扫描和穷举得到的候选对都交给 `FindPairHandoff`。
  分配对规则、累加器 FIX 交接、分段存储和动态循环存储依次提交不带代价的证据。
  `ReusePenaltyPolicy` 排除必须分离或生命周期重叠的分配对，
  每个无序对只按首个符合条件的证据计一次代价。交换两个分配时同时交换每个字节窗口的两侧。
  分配对诊断在 `activations` 中列出被采纳的证据。每项包含新旧操作数的访问位置、
  迭代关系以及可选的字节窗口，按执行顺序排列。不同位置可以在相同偏移处激活惩罚。
  策略按区间编号排列成对的字节窗口，去重后只对其并集计费一次。整块方向性交接证据在放置时覆盖所有窗口。
  离线目录仍保留其他方向性访问位置，因为它们可能在不同的路径上执行。
- A2/A3 Tile 识别器使用同一个定次循环索引识别分段存储与条件化流水级交接。
  对于带谓词的归约临时空间，识别器在同一流水组中匹配受同一循环不变谓词控制的连续级。
  定次循环的后继迭代可执行同一谓词分支，使末级的最后一次临时空间访问与首级的首次加载相接。
  该证明要求谓词在两次迭代中保持稳定，并排除循环内的屏障或任一边界的其他数据访问。
  后继加载必须能够独立下发，包括确定偏移、形状和有效范围。只有选中的分支和共享循环体
  均无可能的 GM 写入时，识别器才接受额外的临时空间交接证据。依赖循环携带地址或 GM 状态的加载仍保留普通流水级偏好。
- 适配器将证据关联到有效生命周期允许复用的纯流水级分离关系。
  放置报告的 `pipeline_turnovers` 按执行顺序列出循环、谓词值、两个流水级及操作数位置。
  严格放置保留这些分离关系。严格放置失败后，`PricePipelineRelaxation` 为每个降级的
  流水级关系计一个单位的代价，对匹配的临时空间交接再加一个单位。
  原有严格惩罚边的权重和字节窗口保持不变。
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
