# AutoLayout 扩展布局选择的实施计划

**状态** — P0.1 至 P2.5 已在 `native-auto-layout-a5-calibration` 实现，范围和证据见下表。原始提案和行号对应 `c9d561216` 及当时已有的 FP8 Right 实现。分支沿用现有公开 API、编译流程和默认策略。

**目标** — 每个候选方案都要明确其保持的算子语义、目标后端实现、分配生命周期及代价。缺少实测数据时仍保留候选。缺少正确性证明时保留原实现并记录原因。保持分块尺寸、循环调度、量化和外部张量契约不变。AutoTileL0 联合规划和 FIXPIPE 类型转换融合另行处理。

## 哪些发现属于 AutoLayout 的职责？ {#which-findings-belong-in-autolayout}

**A5 调研结论。** 保持当前求解器的范围。AutoLayout 为给定的逻辑计算选择物理表示和合法实现。后端定义可生成的实现。本次调研未发现下一次修订必须新增的选项。

| 发现 | 归属与决定 | 原因 |
| --- | --- | --- |
| A · FP8 转置或 Mat 视图 | 属于 AutoLayout，[支持的 MX Right 传输](a5-fp8-vec-to-cube-layout-design.md)已实现 | 两种路线均保持矩阵乘法所见的操作数方向和缩放分组映射。 |
| 直接写入 NZ 的生产者 | 属于 AutoLayout 和后端，已有此能力 | 生产者可直接按选定步距写入 NZ，也可付出重排代价。暂缓新增双输入 FP16 `tile.mul` 变体。它在 Qwen `solve_tril` 中节省 0.57%，需要单独的目标缓冲区，仍保留全部三次推送。 |
| B · 将类型转换融合到 FIXPIPE 存储 | 独立的尾部融合优化 | 需证明舍入、饱和和掩码存储等价。此变换可能消除整个 Vector 内核。 |
| C · 共享一次 FIFO 传输 | 从 AutoLayout 待办中移除 | 两次读取后才归还信用会改变同步和槽位生命周期。AutoLayout 可共享已打包副本，同时逐次计入实际传输。 |
| D1 · 冗余补零 | 在[张量转分块](../passes/13-convert_tensor_to_tile_ops.md)前进行张量规范化 | 证明操作为恒等变换后无需比较代价。移除后已有的存储位置选择逻辑可选用 Mat。 |
| D2 · 从 GM 直接加载到 Mat | 优先使用现有存储位置选择逻辑，暂缓扩展求解器 | 实测案例不需要全局存储空间决策。若证实两条路线在不同约束下各有优势，再重新评估。 |
| E · 同时生成打包和连续的缩放数据 | 先由 PyPTO-Lib 提供实现，暂缓自动选择 | 不透明的量化器需公开双输出实现。选择时需对实现联合计价一次，并考虑两个输出各自的生命周期。 |

## A5 模型调研后的待办事项

- [x] **阶段 1 — 修订算子代价接口。** [算子计价工作包 P1.0–P1.5](auto-layout-operation-costs.md#operator-pricing-architecture) 已通过 64 个输入的回放和强制路线检查。各实现承担主体及私有适配代价。共享转换与实际传输分别计价。
- [x] **阶段 2 — 校准首批生产者。** [FP16 FIFO 实验](a5-vec-to-mat-calibration.md#fp16-fifo-calibration)曾为 64×144 提供特定同价偏好，S5 已移除。
- [x] 已完成[简化代价模型 S0–S6](auto-layout-cost-simplification.md)及设备验证，求解器保持不变。
- [ ] **校准后 — 准备分支评审。** 刷新下列统计，确定以 #3539 为基础的分层 PR 范围，清理后重跑求解器与代码生成检查。

### 暂缓的 PR 清理

2026-12-15 快照。第一组数据对应已推送的校准分支 `69912240a`，第二组包含阶段 2 开始前已跟踪的阶段 1 修改。两组均从合并基点计算。

| 评审基线 | 已推送 | 含阶段 1 | 含阶段 1 的生产代码改动（`src`、`include`、`python`） |
| --- | --- | --- | --- |
| 上游 `main` 的 `dc30eba1e`，合并基点 `a354d1b22` | 181 个文件，+44,897/−887 | 181 个文件，+46,296/−887 | +23,965/−610 |
| AutoLayout #3539 的 `38d07a430` | 127 个文件，+24,646/−725 | 127 个文件，+26,138/−818 | +9,946/−660 |

- 增量还包括测试 7,231 行、基准 6,111 行、文档 2,706 行及其他 144 行。考虑拆分 A5 基准工具（4,973 行）、求解器探针扩展和实验性算子代价表。最近的回放中有 65 项价格变化，选择均保持不变。保留回归覆盖和可复现实验证据。
- 静态检查未确认存在大型无用子系统。`LayoutCostModel::PlanLoad` 与 `ProducerCapabilities::FindImplementation` 在当前仓库中仅有测试调用，删除前需核实外部 API 兼容要求。
- 记录校准决策后，按职责拆分 `extractor.cpp`（6,498 行）及 `auto_layout_pass_test.cpp`（5,904 行），并整合历史计划。

### 输入存储位置的新证据

2026-12-15 在 PyPTO `69912240a` 和 PyPTO-Lib `77d40edbc` 上发现，输入的存储位置在 AutoLayout 之前已确定。`models/deepseek_v4_1_flash/vision.py` 的 `linear_inline` 对两个输入补零。MLP 权重的每个 64×64 窗口均完整。由于 `tile.fillpad` 要求 Vec，`ConvertTensorToTileOps` 已选择将数据加载到 Vec。仅调整后续价格无法选中缺失的 Mat 加载路线。

```text
原路线  GM → Vec → fillpad → set_validshape → NZ 重排 → FIFO → Mat → Right
候选    GM → Mat → Right
```

下表为 Ascend950PR 上保留原输出类型转换时，独立程序有效耗时的降幅。每项比较使用两个合成数据种子、12 个配对块和相同二进制对照。区间为配对 95% 置信区间。板卡兼容性报告为 `NOK`。候选方案通过手工改写暴露，启用 AutoLayout 后测量。尚未验证完整模型加速和一般数值等价性。

| 独立路径 | 改动 | 耗时 µs，原路线 → 候选 | 降幅 [95% 区间] |
| --- | --- | ---: | ---: |
| DeepSeek 视觉 MLP 上投影，225 行 | 直接加载权重 | 1088.010 → 437.605 | 59.78% [59.72, 59.84] |
| DeepSeek 视觉 MLP 下投影，225 行 | 直接加载权重 | 628.108 → 294.327 | 53.14% [53.07, 53.21] |
| GLM KDA Q 投影，转置权重 | 直接加载权重 | 103.643 → 78.202 | 24.55% [23.53, 25.56] |
| DeepSeek 池化预填充，四个查询 | 直接加载 FP8 查询 | 1059.616 → 1018.896 | 3.84% [3.74, 3.95] |
| DeepSeek 池化预填充，单个查询 | 直接加载 FP8 查询 | 2806.142 → 2740.356 | 2.34% [2.17, 2.51] |

**AutoLayout 之外的 D1 实验。** 在张量转分块前，证明输入有效形状覆盖整个分块，消除私有只读权重切片上的冗余补零。确保消费者观察到的填充元数据、底层存储和跨写入读取的值保持不变。从 `kda.py` 调用的 GLM `linear.py:bf16_matmul` 开始。仅移除权重补零即可精确复现直接加载的两个设备二进制。仅移除 `set_validshape` 则复现基线。两条自动管道的预留空间各从 64 KiB 降至 16 KiB。按剩余传输重新计算管道空间，并计入 Mat 驻留。若归约维存在实际尾块，例如 `bf16_linear` 的 16 个 K 元素中仅一个有效，则必须保留补零。

**分别证明。** 视觉模型的权重需根据循环范围和整除关系证明 `min(K - k0, 64) == 64`。两个输入均直接加载后，上投影和下投影分别节省 68.37% 和 61.55%。激活的 M 维存在尾块。保留有效行数时需证明无效行不会影响可观察结果。此论证无法用于去掉归约维尾块的补零。

实际调用的 FP8 查询路径已经使用分块 IR。绕过其载体视图和补零需要查询行全部有效、视图保持比特不变、缩放分组不变且 GM 读取安全。遵守显式指定的存储位置。在 Vec 中组装或量化的载荷可能没有等价的 GM 来源。直接加载键并使用 Mat 视图节省 52.47% 的结果仅来自未被调用的独立解码辅助函数。实际解码使用外部算子。

**重新评估 D2 的条件。** 寻找 Vector 和 Cube 共同读取的 GM 输入。比较一次 Vec 加载加跨核传输与 Vec 和 Mat 各自独立加载。需实测不同条件下的最优路线发生切换，或证明只有一种路线满足容量限制。对于端点固定的私有操作链，先尝试类似 `RhsTransposeRoute` 的两种算子配置。如果选择会消除传输，则须按每个赋值重新计算管道预留。当前求解器视强制预留为固定值，可能误拒可行的直接加载路线。

**相邻实验。** 最初的 Qwen 实验中，FIXPIPE（B）在 `in_proj_ab` 中节省 12.46%，FIFO 共享（C）在 `solve_tril` 中节省 0.54%。后者改变了信用归属，独立的直接写入 NZ 乘法实验则保留了信用归属。仅改变输出存储时，视觉模型两个投影分别节省 3.69% 和 1.17%。Engram 对照辅助函数在两种方案都进行相同缩放视图简化后，掩码存储节省 3.82%。生产 Engram 路径使用外部算子。双输出门控量化器在 80 和 1024 个词元时，仅量化与缩放解包的耗时分别下降 12.74% 和 2.85%。这些整体比较无法给出单条指令的代价。

本机证据与复现文件位于 `build_output/layout-hpc/` 和 `build_output/phase4-{masked,glm,decode,routing,producer}/`。全部设备实验均通过 TaskQueue 执行。

## 实施范围

| 工作包 | 已实现并验证的内容 | 证据及范围边界 |
| --- | --- | --- |
| P0.1 | FP8E4M3FN MX Right 的 Mat 转置视图分别使用 N 和 K，保持两侧缩放因子。 | Ascend950PR 上，K=128、N=32/64/96 的同序 DeepSeek 池化打分耗时下降 34.22%/58.86%/43.71%。独立 K=64 和 K=256 用例通过精确检查。打包 FP4、其他 MX 载荷和部分有效 K 仍缺少证明。 |
| P0.2 | 跨独立操作跟踪 SSA 载荷链，并计入直到交接的物理生命周期。 | 重新排列 128×128 打分用例后，同序真机对比节省 40.73% [40.65%, 40.80%]。别名写入、结果逃逸、描述符修改或不透明同步仍会阻止改写。 |
| P1.1 | 先查询传输协议、步距和生产者合法性，再附加代价。 | 原有用例及 68 个强制方案的选择与降低保持一致。现有实测数据仍限于原范围。未知迭代次数的列乘对照发现了待标定偏差。 |
| P1.2 | 分别解释合法性、代价和容量，并显示所选路径及实际发射路径。 | 已证明的普通未拆分 AIV 交接可与仅在 AIC 的标志共存。AIV 标志会关闭整个发射 AIV 函数的自动同步。拆分和 MX 路径仍需独立证明。 |
| P1.3 | 与混合核展开共享自动管道尺寸计算，并在 Vec 容量中只计一次 C2V 预留。 | 经证明的下界可在展开前拒绝 160×128 打分用例。模型的上界估计只能用作提示。拆分等未能证明的协议和分配仍由最终分配器检查。 |
| P2.1 | FP16 列加支持两种原生 NZ 步距，保持单个向量函数及原逐元素语义。 | 64×144 参考用例的两种直接写入均快于所选重排。静态和动态 64 次循环尚不足以建立与调度有关的通用代价。 |
| P2.2 | 多个兼容读取者共享一次原生生产或重排，每次传输单独计价。 | 双读取者列乘和各强制版本通过真机精确检查。共享路径仍采用解析排序，展平读者、不同执行域和无法证明安全的修改保持保守处理。 |
| P2.3 | 显式 BF16 插入在有效行完整且静态列宽对齐时共享一次普通 NZ 重排。 | 64×64 存储、48 个有效列的编译用例与真机参考一致。掩码列、部分有效的填充源或 FP16 窗口以及部分有效的 MX K 继续排除。 |
| P2.4 | 证明单个 BF16 面板的静态或符号有效行数为正、对齐且在物理范围内。 | 两个 64 次循环的编译用例通过全部八项精确检查。未知范围、符号列和多面板短行仍排除。 |
| P2.5 | 对显式授权的只读 GM 矩阵支持移除连续前导单例轴，保持公开秩和形状。 | 秩 2–5 的对照在 Ascend910 和 Ascend950 均可编译，Ascend950PR 真机结果完全一致，耗时差异未能区分。带间距、非单例、不透明及可变的底层存储继续受现有布局限制约束。 |

对照、哈希和真机运行见 [A5 标定记录](a5-vec-to-mat-calibration.md) 和服务器归档
`build_output/accept-layout/acceptance.txt`。每次真机运行使用一张分配到的
Ascend950PR，板卡兼容性报告为 `NOK`。模型级加速和通用算子代价仍需独立验证。
下文保留原设计及提议的测试，也包含后来被替换的接口设想。

## 为什么先改提取器

求解器在 26 个捕获的问题上均报告 `optimal`，包括含 512 个操作的 GDN 块。该保证仅覆盖已提取的选项。在 DeepSeek V4.1 Flash 原始池化打分程序中，仅改变 `tile_n` 就会排除更快的方案。尺寸为 128 时，移动独立的缩放因子计算也会阻止匹配。

| Vec 载荷 N×K | 当前实现，µs | 显式 Mat 视图，µs | 节省时间，配对 95% 区间 |
| --- | ---: | ---: | ---: |
| 32×128 | 2,681 | 1,764 | 34.19% [34.15%, 34.23%] |
| 64×128 | 3,066 | 1,262 | 58.83% [58.80%, 58.86%] |
| 96×128 | 2,134 | 1,202 | 43.70% [43.55%, 43.85%] |
| 128×128，调整顺序 | 1,791 | 1,061 | 40.77% [40.66%, 40.87%] |
| 160×128 | UB 超限 | UB 超限 | 两者均需 287,648 B，上限为 245,760 B |

以上为单张 Ascend950PR 上独立程序的有效耗时，每次处理 1,024 个词元，每块查询数为 4。调整顺序的对比包含指令顺序变化。原始顺序的 128×128 已生成与显式视图相同的二进制。板卡报告兼容性为 `NOK`。这些结果用于确定验证优先级。参见 [FP8 Right 设计](a5-fp8-vec-to-cube-layout-design.md) 和[算子代价](auto-layout-operation-costs.md)。

## 实施顺序

按以下顺序逐项合入，每一步均保留可强制选择的基线。下文路径中 `AL/` 代表 `src/ir/transforms/auto_layout/`，`H/` 代表 `include/pypto/ir/transforms/auto_layout/`，`UT/` 代表 `tests/ut/`。代码片段说明预期的接口和行为，新标识符为提案。

### P0.1 — 推广 FP8 Right 几何条件

先编写会失败的矩形回归测试。将 `UT/cpp/auto_layout_pass_test.cpp:2692` 中的 `TestMxRightTranspose` 改为独立接受 N 和 K。Vec 和临时区为 N×K，结果和 Right 为 K×N，Left 为 M×K，RightScale 为 ⌈K/32⌉×N。将第 4378 行的 64×64 反例替换为真正不合法的用例。另行测试 64×64，因为它同时改变了 K。

将 `include/pypto/backend/ascend/ascend_layout_spec.h:154` 中的 `RhsTransposeView` 和 `src/backend/ascend/ascend_layout_spec.cpp:544` 的精确形状限制改为按路径查询。第 47 行的 FP16/BF16 插入分类仍单独处理。以下为当前实现和拟议改法。

```cpp
// Before
RhsTransposeView{DataType::FP8E4M3FN, 128, 128}

// Proposed API
RhsSupport CheckMxRightView(const AscendLayoutSpec& target, const ir::TileType& nk,
                            const ir::TileType& kn, const ir::Call& mx);
```

沿用 `src/ir/op/tile_ops/matmul_mx.cpp:172–278` 的矩阵 MX 规则及[分块范围契约](07-boxed-tile-extents.md)。FP8 矩阵 MX 的正物理维度 M、N、K 分别须被 16、32、64 整除。这些是必要条件。还需证明实际打包、未拆分 FIFO、转置 Mat 描述符、Right 加载、缩放绑定、步长及传输字段均受支持。尽可能共享判定逻辑。此步保留完整紧密 E4M3FN 及位保持的 INT8 载体。启用 K=64 和 256 对应路径前，用独立 MX 用例验证。仅通过 MX 类型检查不足以证明传输可行。

在 `AL/extractor.cpp:2274,4684` 保留 MX 消费调用并使用实际源和目标尺寸。在 `AL/vec_to_mat_cost.cpp:345` 按各自方向为打包计价。在 `AL/writer.cpp:1083` 绑定 Right 前验证推导的视图为 K×N。两个缩放操作数均保持不变。下面是 64×128 输入对应的目标降低结果。

```python
# Before
t = pl.tile.transpose(pl.reinterpret_view(keys, pl.INT8), 0, 1)
keys_kn = pl.reinterpret_view(t, pl.FP8E4M3FN)

# After, for the selected Mat view
nk = pl.tile.move(keys, target_memory=pl.MemorySpace.Mat,
                  blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)
keys_kn = pl.tile.move(pl.tile.transpose_view(nk), target_memory=pl.MemorySpace.Right)
```

**验收** — N=32、64、96、128 且 K=128 时保留两条路径，自动选择消除载荷 `TTRANS` 并保留 NZ 打包。强制两条路径，验证缩放坐标 `(k // 32, n)` 和分数完全一致。反例包括 Ascend910、共享中间值、不兼容类型、部分有效视图和拆分管道。非法 N=48 或 K=96 在 MX 验证层测试。160×128 的分配失败不能成为禁止该形状的理由。

### P0.2 — 跟踪定义和使用

替换 `AL/extractor.cpp:4680,4907` 中连续五条语句的窗口。一次建立定义、使用者、执行区域、别名根及写入或同步事件索引。从 MX Right 操作数出发，按 SSA 身份回溯有界链。用区间索引检查冲突。提取复杂度控制在 O(N log N) 以内，每个匹配操作仅归属一个方案。

```text
Before   bitview → create → transpose → bitview → scale work → Right    missed
After    Right ← bitview ← transpose(data=bitview(keys), tmp=create)   matched
         scale work retains its original position
```

在构建因子前发现整条链，避免重复计价。扩展 `H/extractor.h:129` 和 `AL/writer.cpp:1106,2075` 以跟踪精确定义。只删除所选路径的私有节点，保留所有穿插的工作。遇到源或别名改写、有效范围变化、临时区逃逸、未知副作用、屏障或跨执行区域时保留原序列。

存在间隔时，单点 `private_vec_bytes` 不足以描述内存需求。扩展 `H/model.h:242,455`、`AL/model.cpp:273` 和 `AL/solver.cpp:719–819`，加入每种配置的存储区间及相等性检查。物理路径保留临时区至转置结束，并保留目标至打包结束。视图路径保留原始存储至交接完成。打包缓冲区仅计一次。相邻情形继续使用单点表示。

**验收** — 独立缩放计算放在链前、链内或链后均得到相同合法选项。插入别名写入作为反例。在中间加入大块分配，强制两条路径并核对 UB 峰值及语句顺序。统一移动转置的规范化过程也会改变调度和生命周期，因此优先局部匹配。

### P1.1 — 分离目标能力与价格

P0 后将相同分层用于其他交接。在 `include/pypto/backend/ascend/vec_to_mat_boundary.h:47`、`src/backend/ascend/ascend_layout_spec.cpp:47,68,430`、`AL/model.cpp:294,710` 和 `AL/extractor.cpp:3533` 中，将重复的类型限制改为针对传输、间距和生产者的检查。对于整字节载荷，根据元素字节数推导面板宽度。显式插入、未拆分 FIFO、拆分 FIFO、聚合、填充间距和直接写入分别验证。打包 FP4 和缩放载体需要独立的地址证明。

```cpp
// Before, one native insertion family
constexpr int64_t kPanelCols = 16;

// Proposed, after validating the specific instruction and whole-byte payload
const int64_t panel_cols = 32 / dtype.GetByte();
const auto legal = EnumerateSupportedRoutes(site);
const auto prices = PriceVecToMatRoutes(model, site, legal);
```

证据覆盖不足时继续保留合法候选。在 `AL/vec_to_mat_cost.{h,cpp}` 和 `AL/operation_prices.cpp:236,455` 中分开记录解析估计、实测来源和平局偏好。在解析别名、记录共享副本并确定合法布局后才冻结价格。每个生产者、局部转换和实际传输各计一次。

**验收** — `tests/benchmarks/a5_vec_to_mat/producer_sweep.py:42` 的 64×64 FP16 列乘在 15、16、64、65 及未知循环次数下应给出相同的四个打包选项。目前仅 16 和 64 选择填充寄存器写入。在宽度 144 和 160 上复测。移除曲线只应影响价格来源、估值或排序。改拟合前先测边界案例，持平时保留不确定性。整核计时不直接充当单条指令价格。

### P1.2 — 解释缺失选项并缩小排除范围

复用 P0.1 的内部拒绝原因枚举。扩展 `H/model.h:480`、`AL/extractor.cpp:2190,2338,3533`、`AL/auto_layout_pass.cpp:106` 和 `tests/benchmarks/auto_layout_solver.cpp:407,475`，提供以调用点和实现为键的可选确定性诊断。包含创建因子前被排除的站点，报告第一个未通过的证明。在独立探针模式中输出，保留现有 TSV 列。拟议输出如下。

```text
Before  unavailable   No solver configuration for this route at the site
After   mat-view      excluded    source_alias_written
        register-nz   legal       analytical_price    outside_profile
        mat-view      selected    emitted             transpose_view
```

只有独立核验生成结果后才报告 `emitted`。仅在依赖及所有权分析能证明区域独立时，缩小手动标志和管道的全函数排除范围。交接涉及标志、共享管道 ID 或顺序未确定时保留保守回退。若失败分量与其他分量共享 GM 表示且无法重新验证组合方案，则保留全程序回退。

**验收** — 两区域测试仅改变无关区域的标志，符合条件的区域仍保留选项。冲突标志阻止受影响的实现。分别固定证明不足、价格缺失、容量冲突及代价落败的诊断结果。

### P1.3 — 与混合内核降低共享管道存储计算

160×128 的求解方案成功写回，之后 `ExpandMixedKernel` 为 C2V 环形缓冲区预留 163,840 B Vec 空间。将 `src/ir/transforms/utils/cross_core_pipe.cpp:427–536` 的尺寸计算提取为纯函数，在 `include/pypto/ir/transforms/utils/cross_core_pipe.h:115` 声明。由 `src/ir/transforms/expand_mixed_kernel_pass.cpp:2970` 经 `BuildAutomaticPipeSetup` 调用，并由 `AL/extractor.cpp:2370` 根据预测的物理传输调用。遵循公共槽大小、方向、实际深度、显式预留和后端覆盖参数。

```text
Before  solver writeback ok → reserve_buffer(size=163840) → allocator overflow
After   C2V 81920 × 2 → Vec budget 245760 − 163840 = 81920 B before live tiles
        V2C storage → Mat budget, never deducted a second time from Vec
```

扩展 `H/model.h:455` 和 `AL/solver.cpp:719,3158`。每条管道的固定预留仅计一次。容量检查时按所选方案重新计算共用槽的最大值，并纳入 P0.2 的别名生命周期及私有区间。区分已证实的超限和未知估计。已证实冲突时重试其他方案，预测不确定时保留基线，以最终分配为准。搜索预算耗尽不能证明无解。

**验收** — 对比 128 和 160、默认及自定义深度、单向及双向管道、显式预留场景下的预测值和实际 IR。验证临界用例中低价候选超限而另一候选可用。两者均超限时报告共同原因，不改变深度或分块。

### P2 — 逐项扩展证明范围

诊断和资源检查完成后开始，每行单独实施并设置正反例。

| 修改及位置 | 当前限制 → 拟议证明 | 验收用例 |
| --- | --- | --- |
| 生产者实现，`AL/nz_register_producer.h:96`、`AL/nz_register_producer.cpp:608,823` | 原生转换和列乘白名单 → 每次增加一种降低，验证类型、通道映射、掩码、舍入和饱和 | 完整面板写入恰好覆盖每个元素一次。部分掩码或不同舍入保留原生产者 |
| 共享使用，`AL/nz_register_producer.cpp:733`、`AL/extractor.cpp:3600`、`AL/writer.cpp:2075` | 单读者 → 证明各消费者使用共同物理表示且生命周期安全 | 两个兼容消费者共享一次打包，计两次传输。平坦布局读者保留原存储或使用合法副本 |
| 有效窗口，`AL/extractor.cpp:2892,3559`、`AL/model.cpp:710` | 仅完整物理块 → 证明有效范围、填充、缩放分组及传输覆盖 | 完整对齐存储且有效 N 较短时结果一致。K 分组数变化或别名修改有效范围时阻止该路径 |
| 符号尺寸，`AL/extractor.cpp:387,462,2808,3261` | 静态形状或回退 → 将整除、边界及最坏存储证明与预期迭代次数分开 | 支持相应降低且 N=32×q，1≤q≤4。上界未知时保留当前布局 |
| 秩和视图，`AL/extractor.cpp:588,3205`、`AL/model.cpp:216` | 二维 Vec 和有限 GM 秩 → 证明连续且保持步长的矩阵投影 | 紧密存储的首维为 1 时保持地址。跨步批次、不透明别名或外部布局变更保持固定 |

## 验证与完成标准

每次改动执行以下检查。拟议基准驱动是唯一新增测试文件。保持现有接口、索引及中英文[校准记录](a5-vec-to-mat-calibration.md)同步。

1. **回归测试。** 扩展 `UT/cpp/backend_extension_test.cpp` 检查目标支持，`UT/cpp/auto_layout_pass_test.cpp:2692` 检查提取和生成路径，`UT/cpp/auto_layout_solver_test.cpp:1228–1261` 检查容量及共享计费。扩展 `UT/ir/transforms/test_auto_layout_vector.py:237` 检查排列及写入，`test_expand_mixed_kernel_a5.py:896` 检查实际管道设置，`test_auto_layout_storage.py` 检查所有权和投影。
2. **本地构建。** 使用当前工作区、固定的运行时和匹配的工具链。在卡外执行以下检查。

   ```bash
   source .claude/skills/testing/load-env.sh
   cmake --build build --parallel "$PYPTO_BUILD_JOBS" --target pypto_core auto_layout_solver \
     pypto_auto_layout_pass_test pypto_auto_layout_solver_test pypto_backend_extension_test
   ctest --test-dir build --parallel "$PYPTO_TEST_JOBS" --output-on-failure \
     -R 'pypto_(auto_layout_(pass|solver)|backend_extension)_test'
   export PYTHONPATH="$PWD/python:$PWD/runtime:$PWD/runtime/python:$PWD:$PYTHONPATH"
   python -m pytest -n "$PYPTO_TEST_JOBS" -q tests/ut/ir/transforms/test_auto_layout_vector.py \
     tests/ut/ir/transforms/test_expand_mixed_kernel_a5.py tests/ut/ir/transforms/test_auto_layout_storage.py
   ```

3. **重放。** P0.1 新增 `tests/benchmarks/a5_vec_to_mat/mx_right.py`，沿用 `onboard/emit.py` 的编译方式。自动选择组导入 PyPTO-Lib `77d40edbc` 的原始 `_prefill_index_scores`，另加独立缩放计算换序和矩形 MX 用例。保存优化前 IR，使用现有探针，将列表中的站点编号赋给 `site`。

   ```bash
   solver=build/tests/ut/cpp/auto_layout_solver
   "$solver" list-vec-to-mat before.msgpack
   "$solver" force-vec-to-mat-sites before.msgpack physical.msgpack "$site=vec-transpose"
   "$solver" force-vec-to-mat-sites before.msgpack view.msgpack "$site=mat-view"
   ```

4. **硬件验证。** 先检查 IR、生成的 AIV/AIC、缩放操作数、打包、二进制哈希和分配峰值。共享服务器仅通过 TaskQueue 使用一张自动分配的卡及队列提供的逻辑编号。保持可见性设置不变。使用 Ascend950 ONBOARD 和 PYPTO 规划器，记录编译器、加载的扩展、工具链和板卡版本。驱动在每个进程中编译一个比较版本，TaskQueue 提交命令与计时流程见服务器验收记录。

   ```bash
   python tests/benchmarks/a5_vec_to_mat/mx_right.py build_output/mx_right/auto \
     --solver "$solver" --n 64 --k 128
   ```

5. **比较。** 使用非均匀 E8M0 缩放和打乱的页，与独立 CPU 参考逐项核对 FP32 分数及掩码，要求完全一致。比较自动及两条强制路径的二进制。对不同二进制计时，交错运行相同基线对照。两个新种子各六个平衡分块，每组预热 10 次、计时 25 次。报告所选耗时与实测最快耗时之比、配对 95% 区间及从重复基线区间得到的对称噪声带。未能区分时视为持平。启用偏好前调查任何明确退化。
6. **保护现有路径。** 重放 26 个输入，覆盖 Qwen `wy_fast`、`chunk_o`、`chunk_h`、MTP 及 Ascend910 对照。对比合法选项、所选代码、存储峰值、编译耗时、搜索评估数和求解回退。持续观察 64 种布局位掩码、每个操作 65,535 种配置、树宽 8、评估数和袋状态数各 100,000 的上限以及三次容量重试。仅在有复现用例时调整上限。不得为满足上限而静默删除合法选项。

**完成标准** — 审计中的每项限制都有正例和最接近的反例，或有明确记录的缺失证明及可复现的排除原因。保留必要的语义、硬件、存储和 ABI 约束。明确记录尚未支持的用例。逐项评审后再扩大支持范围。
