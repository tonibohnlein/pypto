# 在 may-alias 模式下取得 Qwen 的同步所有权

**目标。** 在 A2/A3 TensorMap 上使用 `--gm-alias-policy may-alias`、`autosync_disjoint_gm=False`，不提供 `gm_disjoint_pairs`，由 PyPTO Local AutoSync 编译全部 32 个 prefill 和 34 个 decode 叶函数。允许保守的局部计划。对合法重叠的实参，入口必须保持程序约定的取值和顺序。如果入口拒绝重叠或把重叠分支交给 PTOAS，只能算部分完成。

## 基线

固定编译器 `a3fa7c4cf`、资格测试库 `182990263e` 及其已有的 decode ABI 补丁、PTOAS v0.80、40 层、batch 1、prefill 长度 256、启用标量 GM DMA、策略 `conservative_prefix`。记录工具、输入、模型和补丁的哈希，比较编排代码和各单元的 PTOAS 参数。[基线及 ABI 补丁](../../../../tests/benchmarks/prefill_sync/upstream61) · [资格测试程序](../../../../tests/ut/ir/transforms/qualify_qwen_whole_model.py)

| 入口 | may-alias / selective 所有权 | 缺少的单元及首个证明义务 |
|---|---|---|
| Prefill | 26/32 · 32/32 | `qk_pv_partial_plan`、`qk_pv_single_block`、`qk_pv_single_block_0` 各有两个端点，六个局部计划均已验证。当 `block_table` 与 LM head 的 `out` 重叠时，需要证明读者在覆写前完成。 |
| Decode | 32/34 · 34/34 | `attn_swpipe` 的两个端点。编译器先检查调用方，再进行局部规划。若 `seq_lens` 与 `k_cache` 重叠，先前的写必须在后续缓存读任务领取前发布。诊断中的写者允许提前解析。 |

Selective prefill 合约还覆盖 K/V cache 写者，decode 涉及更多元数据和写者组合。首个拒绝原因及 selective 中的实参对均不足以确定所有必要修改。保留 `qkpv_order` 的私有存储证明，以保守规划的 `rope_kv_cache` 为对照。[调用证明](../../../../src/ir/transforms/utils/sync_gm_invocation.cpp) · [混合单元所有权](../../../../src/ir/transforms/utils/peer_fifo_pair.cpp)

## 阶段 1 — 列出冲突并确定读取值

在 `CachedReadRefusal` 和 `StableAcrossDispatches` 旁增加可选的审计模式，复用生产路径的写摘要和任务查询，保留正常模式下首个拒绝及原有预算。对每个冲突记录入口形参、实际视图与字节区间（或未知边界）、读写任务的动态出现位置、分支和循环上下文、需要的完成或发布关系、首个未证明步骤及预算耗尽情况。合并重复证据，标记不完整的清单。同一次混合派发内的端点冲突与同一提交点的不同执行须分别检查。

对两个端点及每个中继，记录实际提交点、是否提前解析、运行时是否跟踪每个相关实参（含手动退出跟踪），以及该边来自显式依赖还是自动跟踪。未知字段须明确标示。单凭描述符被跟踪或提前解析标志，不能证明边存在或确定其保证的时序。

用可区分且合法的新旧元数据值构造小型参考执行，确认读取应得到入口值、先前写入的值，还是顺序未定义。沿包装函数及实际编排代码追踪依赖和存储生命周期。提交顺序、输入参数标注或不同的张量描述符都不能单独证明安全。

**验收。** 覆盖全部四个单元，复现 58/66 和 selective 的 66/66。区分已有顺序、可证明字节不重叠、证明器能力不足、真实缺边和语义未定。值语义未定时不做改变语义的改写。

### 阶段 1 主机验证结果

对固定版本的 40 层模型重新编译，may-alias 下 prefill 为 26/32，decode 为 32/34；使用选择性不相交合约时分别为 32/32 和 34/34。四次编译的内核、编排代码和各单元 PTOAS 同步插入审计均与基线一致。三个 prefill 混合单元共有六个提交点。私有 `qkpv_order` 的四个发布检查和四个覆写检查均通过。外部 `block_table` 对 LM head 有六个未证实的读后覆写义务，对 RoPE 的 K/V cache 有 48 个跨任务义务。另有 20 个与同步 fence 写相关的比较均已证明不相交。[主机验证记录](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/gate1.json) · [Prefill 清单](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/prefill.json.gz)

Decode 的 20 个跨任务义务均在并行 task-ID 收集处停止。另有四个同次提交的组合：AIC 读取 `seq_lens` 或 `block_table`，AIV 写入 K 或 V cache。跨任务依赖无法解决同一次提交内的顺序。共享字节主机参考验证了旧值与新值产生不同结果；真实重叠时应观察哪个版本仍需确定。两项清单都未耗尽任务查询预算。[Decode 清单](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/decode.json.gz) · [完整结果](../../../en/dev/ir/62-local-autosync-qwen-may-alias-plan.md)

## 阶段 2 — 优先证明 prefill 已有的任务链

从 LM head 最终的 `spmd_submit` 向前追踪。它消费 `final_normed`，没有显式列出 attention 读者。检查最终 RMSNorm、隐藏状态的生产者以及层和窗口之间的汇合点，覆盖执行及跳过的分支，并对清单中的其他写者同样验证。自动依赖必须由实际发射的描述符、作用域和提前解析模式保证。每条发生读取的路径都覆盖其完成时，才可在汇合点保留证明。若跨次执行存在两种先后关系，也要独立检查写者至缓存任务领取的方向。[任务出现顺序证明器](../../../../src/ir/transforms/utils/sync_task_occurrence.cpp)

现有自动前驱检查只识别同一实际描述符的单跳关系；对读者至后续写者的查询禁用了该检查。将 attention → MLP → 保存的隐藏状态 → 最终 RMSNorm → LM head 视为待验证的候选链。逐跳核实发射的运行时依赖是否存在、约束任务执行还是领取。对覆写必须保证所有相关读者在写者执行前完成。测试显式和自动依赖混合的中继链，包括提前解析、退出跟踪和移除依赖的对照。

**验收。** 每个恢复的实参对都有真实重叠的正例，以及从汇合中移除最后一个读者的反例。覆盖空窗口、跳过窗口和第二次执行。每次更新重新检查三个单元，报告剩余冲突。纯证明修改应保持编排及原有已取得所有权的叶函数代码。真正缺边的情况进入阶段 4。

### 阶段 2 主机验证结果

任务次序证明现在可以识别同一个 CHIP 分支中互斥的提交。若条件仅取决于入口处不变的值，重复访问也不会改变所选分支。prefill 的 `BATCH_DYN` 来自入口张量描述符，单批次分支中的 attention 和分组分支中的 RoPE 无法在同一次调用中共同执行。这消除了 24 项跨分支证明义务。

对于共同执行的任务，证明器可以组合显式任务 ID 和 TensorMap 自动依赖。它在每条执行路径上保留最近一次提交对非空、直接命名的私有张量的登记，检查生产者的 INOUT / OUTPUT_EXISTING 和消费者的 INPUT / INOUT 方向及跟踪开关。中间提交和不透明调用会清除记录，并行收集不使用此规则。提前解析只保证执行顺序时，缓存读取仍需另证领取前的 GM 发布。测试覆盖同一张量上的读写、跳过和重复访问、跟踪关闭、提前解析和合流时漏掉最后一个读者。[运行时依赖规则](../../../../runtime/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/dep_compute.h) · [主机测试](../../../../tests/ut/ir/transforms/test_ordinary_cached_gm_read.py)

| prefill 冲突 | 阶段 1 未证 | 阶段 2 未证 | 剩余义务 |
|---|---:|---:|---|
| 不同分支的 RoPE K/V | 24 | 0 | 两者互斥。 |
| 同一分支的 RoPE K/V | 24 | 24 | 六个读者、两个缓存参数，各须证明两个访问方向。手工 RoPE 提交等待本次的 `rope_ready_deps[0]` 和 `kv_tail[layer * 16 + b]`，不能由单次依赖推出所有层和行的次序。 |
| LM head 覆写 | 6 | 6 | 六个 attention 读取均须在写入 `out` 前完成。 |

在活跃窗口内，attention 经过输出投影和 post-RMSNorm，随后汇合 post-norm 任务 ID。MLP 输出转换（22/46）接收最多四个 down-projection 任务 ID，以 INOUT 方式登记 `window_done` 的行视图。保存最后一个 token 前，带条件的 CHIP `get_tensor_data` 会等待与整个 `window_done` 描述符重叠的已登记写者。要使用这条边，还须证明每个活跃读者到达相应的转换任务、该行视图非空且窗口实际执行了等待。两个最终提交均允许提前解析，`final_hidden` 和 `final_normed` 的传递本身也无法证明所有读者都已完成。目前这 30 项义务均未获证明，尚无证据表明运行时缺边。[标量读取的运行时等待](../../../../runtime/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/runtime_core.cpp)

四次 40 层主机编译的内核、编排、下游同步插入选项和所有权与阶段 1 一致。may-alias 下 prefill 为 26/32，decode 为 32/34，选择性不相交模式分别为 32/32 和 34/34。清单枚举完整，所有查询均未耗尽预算。[阶段 2 验证记录](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/gate2.json)

## 阶段 3 — 验证 decode 的循环携带任务 ID 和缓存领取时序

先定位确切的拒绝位置。已发射 IR 中存在 `parallel(0, 16, 16, init_values=(cur, prev_out_tid))`，携带单元素任务 ID 数组。零次迭代直接转发初值；一次迭代在自身作用域绑定实际归纳变量，执行一次并把 yield 绑定映射到结果。多次并行迭代优先复用已有的不同槽位收集证明。只有观察到确有必要且可证明每个槽位写者唯一、汇合等待所有必要 ID 时才扩展。槽位冲突、遗漏读者和未知执行次数都要保留明确拒绝。[任务 ID 收集和别名测试](../../../../tests/ut/ir/transforms/test_ordinary_cached_gm_read.py)

还原任务 ID 只能确定前驱，不能将执行顺序提升为领取前的写回保证。即使写者提前解析，如有独立验证的中继保证发布后才能领取，仍可通过证明。没有这种路径时转入阶段 4。可评估在相关提交点关闭提前解析，或采用目标平台已验证的非缓存读；还必须证明读取值和普通读写顺序正确。

**验收。** 覆盖零次、一次、多次的正反例，重跑 decode 清单。对恢复的缓存读证明 GM 写回早于读任务**领取**，覆盖层间重复执行。仅在执行前等待可能晚于缓存失效。同一派发内若 AIV 写与 AIC 读可能重叠，单独验证，派发之间的边不能约束同次派发的两个端点。剩余义务进入阶段 4。阶段 1 完成后，阶段 2 和 3 可独立推进。

### 阶段 3 主机验证结果

decode 首个并行循环 `parallel(0, 16, 16)` 携带 `prev_out_tid[1]`。唯一一次访问的归纳变量为 0，复制任务的 ID 写入槽 0，再传给下次提交。仅支持该循环后，20 项跨任务查询仍停在后续并行收集处。输出投影会填写 50 槽数组中的 26 个槽；下投影用五个并行行和每行 17 个顺序列填写 `row * 17 + column` 对应的 85 个槽。

零次访问返回初值，一次访问在正确作用域中求得 yield 结果。多次访问时，证明器跟踪生成代码实际使用的数组存储，验证每槽的写入访问唯一，并检查消费者真正使用的依赖。数组替换、多访问竞争写入、编译器派生的任务汇合覆盖原数组时均拒绝该证明。数组重放最多覆盖 128 槽，保留原有工作量和路径状态预算。[任务次序证明](../../../../src/ir/transforms/utils/sync_task_occurrence.cpp) · [重叠、漏读者及提前领取测试](../../../../tests/ut/ir/transforms/test_ordinary_cached_gm_read.py)

| decode 在 may-alias 下的证明义务 | 阶段 2 | 阶段 3 |
|---|---:|---:|
| 存储已证不相交 | 226 | 226 |
| 不可能发生的提交次序 | 0 | 4 |
| 跨任务次序未证 | 20 | 16 |
| 同一次派发内的重叠未解决 | 4 | 4 |

四项消除的义务均涉及两种元数据：token embedding 写 `next_hidden` 的提交早于全部 attention，greedy sampling 写 `sampled_ids_out` 的提交晚于全部 attention。各自反方向仍需证明完成顺序。此次没有新增任何缓存读取的发布保证。

**移交阶段 4。** 首个生产拒绝现在指向 AIV 写 `k_cache` 后下一次 AIC 缓存读取 `seq_lens`。混合 attention 允许提前解析，七个前驱槽不足以证明跨层写入发布早于领取，也无法决定同一次派发中 AIC 读取和 AIV 存储的先后。四项同派发重叠分别涉及 `seq_lens` 或 `block_table` 与 K 或 V 缓存。须先明确实际重叠时元数据读取应获得的值。其余 16 项跨任务查询仍未证明次序，本轮均未因收集形状或预算而停止。

四次固定配置的 40 层主机编译所得内核 C++、编排及各单元 PTOAS 插入标志均与阶段 2 一致。may-alias 下 prefill 和 decode 分别拥有 26/32 和 32/34；选择性不相交下拥有全部 66 个叶子。[阶段 3 验证记录](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/gate3.json)

## 阶段 4 — 修复已确认的编排缺口

若读者需要覆写前的值，在对应写者处汇合尚未完成的读者 ID，跳过分支时保留已有读者。若须读取新值，证明发布并延迟缓存读者的领取。若值在语义上应跨越覆写而保持入口值，可评估私有快照：复制在任何破坏性写之前完成，消费者具有依赖，新存储及其生命周期可证明，只重定向对应的读和派生视图。需要观察后续写入时，不得使用入口快照。重叠语义未定义或值有歧义时，先记录局限并确定合约。

在副本上构造候选编排，重新计算调用证据，验证两个方向和原有混合单元协议后再发布。若常见的不重叠调用将承受额外复制或串行化，可评估用运行时字节区间检查选择快速路径和完全由 PyPTO 负责的重叠路径。按效果和动态任务建模，记录新增边、复制字节、临时空间生命周期及编译时间。[已有存储改写](../../../../src/ir/transforms/utils/sync_managed_table.cpp) · [独立移除依赖的测试](../../../../tests/ut/ir/transforms/test_partial_attention_table_lifetime.py)

**验收。** 每项修复验证真实重叠、不重叠对照和单独移除所需依赖或复制的反例。检查值、缓存可见顺序、跳过及重复执行、失败时整个混合单元回滚。如同次派发内需要新的跨核协议，进入单独的设计检查，待验证后再计入所有权。

### 阶段 4 主机调查 — 元数据应取哪个值？

固定版本的 decode 中，AIV 为 RoPE 读取 `seq_lens` 并追加 K/V。两端随后依次执行全 GM 缓存失效、GM fence、混合核会合和再次失效，AIC 在此之后才读取长度和页号。该序列保留在 Buffer IR 和生成的 PTO 中（阶段 3 may-alias 的 `attn_swpipe.pto` 第 61–64、1285–1288 行）。这是同一派发内现有的候选发布边界。即使证明它覆盖目标字节且保证可见性，也只覆盖追加后的读，不能证明入口快照、阶段 0 各工作核之间或跨层的顺序。

组件参考 `test_paged_attention_pypto.py::golden_attention` 在追加前将页表转成 int64，并使用测试用例中给定的序列长度。prefill 参考先复制 K/V，页查询结束后才写回。模型 ABI 声明元数据为输入、缓存为输入输出，但未规定通过另一个参数覆写元数据时的取值。

在库 `182990263e` 上运行实际组件参考，让一个 int32 输入与 BF16 缓存追加行共享四个字节。新旧页号和长度均有效。查询为零，所选输出通道就是有效行的算术平均值。以下每种情况都分别验证了 K 和 V；长度测试在主机上使用 BF16 次正规数的位模式。[可复现的主机测试](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/overlap_probe.py)

| 输入位置 | 组件参考 | 按追加后的实际字节查询 |
|---|---:|---:|
| 不同存储（四个对照） | 12 | 12 |
| 页号重叠，1 → 0 | 12 | 10 |
| 长度重叠，2 → 1 | 12 | 20 |

在编译器 Python 环境中，将固定版本的库根目录及其 `models/qwen3_14b` 加入 `PYTHONPATH` 后运行测试。这八个主机结果可以区分两种契约；设备上的重叠执行以及跨层的完整入口语义仍待验证。Qwen 已确定入口语义：所有层和窗口都读取 `seq_lens` 和 `block_table` 的入口值，缓存和输出仍写回调用者存储。入口须逐一显式声明这两个形参。编译器在可能的覆写之前生成无条件私有副本，再验证调用证据。未标注的输入保留原有语义。阶段 5 首先衡量无条件复制的代价。

### 阶段 4 的主机实现与验证

CHIP 入口通过 `pl.func_attr({"entry_value_params": "seq_lens block_table"})` 显式声明输入值契约。编译器检查一维 int32 元数据只读，在首次提交任务前用 TensorMap 同步读写复制到本次调用的私有存储，并重定向原有读取。K/V 和输出仍写入调用者的存储。本次 prefill 复制 12 个逻辑字节，decode 复制 132 个逻辑字节，各使用两个私有张量。普通调用分析在改写后的 IR 上重新验证初始化先于任务领取，并检查私有张量的实际分配尺寸。主机重叠对照覆盖零次、一次和三次读取，去掉声明后可观测到覆盖后的值。[模型补丁](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/qwen-entry-values.patch) · [重叠测试](../../../../tests/ut/ir/transforms/test_entry_values.py)

40 层模型在 may-alias 且没有不相交参数对的严格验证下，prefill 由 26/32 恢复至 32/32，decode 由 32/34 恢复至 34/34。四个恢复的混合模块均关闭下游同步插入。显式关闭插入时，29 个 prefill 和 33 个 decode 模块的内核 C++ 均一致。设备上的重叠正确性和开销由阶段 5 验证。[主机验证记录](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/gate4.json)

## 阶段 5 — 验证 66/66 并衡量代价

1. 两个入口均使用 may-alias 和 `--require-pypto`。要求 32/32 和 34/34，原委托端点均有局部规划凭据，混合单元原子取得所有权，每个已取得所有权的单元禁用下游同步插入。保留 selective 66/66 对照，分别报告所有权和精确或保守规划。
2. 使用独立的小型任务图回放检查物理字节及运行时缓存规则。覆盖分立分配、完全及部分重叠、同分配内不重叠切片、读写两种顺序和不同次迭代。用同一组算子构造不同嵌套循环或分支的留出样例。对照基线解释生成代码中的新增边和复制。
3. 主机验证完成后安排 910B2 配对实验。确认实际设备地址区间在输入准备后仍保持重叠；用合法且可区分的元数据核对输出与缓存状态，对不重叠输入运行全深度 Qwen。用双方合约均允许的输入比较入口延迟、吞吐并记录噪声对照，单独记录重叠路径耗时和临时空间。分别报告主机所有权、设备正确性和性能。

### 阶段 5 主机验证结果（4303bfa67）

40 层、未标注的 may-alias 和选择性不相交两组构建分别复现阶段 3 的 58/66、66/66 和所有运行时源码哈希。启用入口值后，prefill 有 25 个精确、5 个保守（含 RoPE）和 2 个直接对端叶函数，decode 有 32 个精确和 2 个保守叶函数。在放置后的 IR 中删除页表副本，prefill 的 6 个受影响端点都回退。decode 中单独删除任一副本会让两个注意力端点一起回退。[主机结果](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/gate5-host.json)

常规路径对 4 个混合模块显式关闭 PTOAS 插入，其余 58 个模块使用事件标记。用全模块 RealizeSync 重新编译同步前的 IR 后，62 个模块全部显式关闭插入，66 个内核与两个编排文件均逐字节相同。[全模块检查](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/verify_whole.py)

独立主机模型从编译器准备后的入口获取任务参数，对两种提交顺序和四种物理布局枚举提交、领取、执行的顺序，包含跳过中间一轮的情况。24 个用例的 123,288 种调度均保留入口值，去掉复制后出现 51,660 种错误调度。关闭领取时缓存失效后，所有非空图都读到旧值。每个读任务只模拟一次标量读取。[重放](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/replay_entry.py)

两个入口各增加两个同步复制循环，复用原有分配调用，静态提交和依赖设置位置数量保持一致。设备主对照在独立输入上比较快照和普通 may-alias。第四组在选择性不相交契约上增加复制，prefill 内核重命名后相同，decode 的注意力调度有变化。第四组与快照组之间还存在 decode LM head 的调度差异。设备正确性与配对计时待验证。[设备重叠辅助函数](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/resident_overlap.py)

## 阶段 5 从源码执行设备任务

从本版本运行 910B2 配对实验，保持默认配置不变。申请设备前先生成八组程序。[准备脚本](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/prepare_device.py) 要求本地 pypto-lib Git 仓库包含 `182990263ee87ef29c835ead20a716e3f4aa3d19`。脚本在两个独立克隆中应用 decode ABI 补丁，只在其中一个加入入口值标注。原始库保持不变，无需输入压缩包。

编译本工作树的 PyPTO 扩展并启用测试绑定。使用匹配的运行时、TensorMapAndRingBuffer、a2a3 和 PTOAS 0.80。在 PyPTO 根目录将 `LIB` 设为本地 pypto-lib 仓库路径，将 `RUN` 设为磁盘上尚不存在的绝对输出路径。测试驱动沿用此环境。

```bash
export PYTHONPATH="$PWD/python:$PWD/runtime/python:$PWD/tests/ut/ir:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYPTO_CACHE=0 PYPTO_REBUILD_FROM_PTO=0
TOOLS="$PWD/tests/benchmarks/prefill_sync/qwen_may_alias"
python3 "$TOOLS/prepare_device.py" --library "$LIB" --output "$RUN"
```

八组均须通过验证。[参考摘要和契约](../../../../tests/benchmarks/prefill_sync/qwen_may_alias/device-inputs.json) 包含两种选择性 ABI 和各组原始运行时文件清单的摘要。清单覆盖内核与编排 C++、编译元数据和内核配置。若有差异，保留凭据并在计时前排查。两组 snapshot 还会重新验证严格全模块所有权。

用 `CompiledProgram.from_dir(path, execution_mode=ExecutionMode.ONBOARD)` 和常驻 ChipWorker 加载 `$RUN/{prefill,decode}/{ordinary,selective,snapshot,copy-control}/compiled`。同级 `receipt.json` 记录参数顺序、形状、类型、所有权和哈希。使用 `$RUN/live-lib` 中的输入与参考计算。记录编译器、扩展、运行时、工具链、物理卡、频率、实际调用和原生代码段哈希。

1. **不重叠输入正确性。** 四组均运行 batch 1、40 层、完整的首块 256 token prefill 以及历史跨页的单步 decode。核对实际长度和槽映射。种子取 4107 和 4111，每组相同输入至少重复三次。提前声明容差。将输出、隐藏状态、确定性 ID 和调用者 K/V 与固定版本参考及重复运行对比。保留失败记录，隔离错误或不稳定的样例。
2. **设备地址重叠。** 仅运行 snapshot。每个入口分别测试 `seq_lens`、`block_table` 与 K、V 重叠。参考计算使用不可变元数据副本。在已确认会追加写入的第零层物理槽调用 `$TOOLS/resident_overlap.py` 的 `seed_row`。参考、不重叠快照和重叠快照使用相同的初始字节。将常驻 BF16 分配和返回的偏移传给 `resident_alias`。保持所有者存活，记录传输后实际描述符地址、字节区间和入口字节，包含非零偏移。要求缓存写入真正改变重叠字节，无变化时标记为未覆盖。对照两个参考检查最终输出、写入行和未修改区域。每次运行前重置输入。禁止向无保护的实时读取传递已被覆盖的索引。
3. **配对计时。** 条件允许时至少用两张物理卡。各组预热，在计时外重置输入。每卡每项对照至少 24 个平衡的 AB/BA 配对块。测量不重叠输入的 snapshot 减 ordinary、copy-control 减 selective、snapshot 减 copy-control，以及通过验证的重叠 snapshot 减相同初值的分离 snapshot。报告上述 decode 调度差异。前后运行同一对象的 A/A。计时覆盖完整同步入口，包括初始化和提交。分开记录设备耗时、主机墙钟时间、输入传输、分配和编译。单独采集性能计数。
4. **交付证据。** 分卡和汇总报告微秒、token/s、实验组减对照组、样本量和配对 95% 区间。先按物理卡合并重复实验，再对卡和卡内块重采样，与 A/A 漂移比较。除逻辑复制量 12/132 字节外，尽量报告分配器取整后的私有空间与工作区峰值。附原始计时、检查、种子、覆盖证据、驱动、版本、偏差和已验证的校验和。分别报告主机所有权、设备正确性和性能。
