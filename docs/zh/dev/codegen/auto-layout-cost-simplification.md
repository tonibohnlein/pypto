# 简化 A2/A3 与 A5 的 AutoLayout 代价模型

**S0–S6 已完成。** 下文保留基线与原计划。提取阶段使用类型明确的辅助函数，
返回标量代价或 `LoadPrice` 数值对，并保留解析估价作为回退。树宽动态规划及其接口
保持不变。参见[现行代价模型](auto-layout-operation-costs.md)与
[设备验证](a5-vec-to-mat-calibration.md#最终模型和独立验证)。

**实施计划。** 基线为 `native-auto-layout-a5-calibration` 的
`5ce31d8c676eaf1c4644c3647bbe8b3fa2d93a2d`，行号均指该版本。
以 `native-auto-layout` 的 `38d07a430` 为简单解析估价的参考，
保留已扩展的[合法布局选择](auto-layout-implementation-plan.md)和存储证明。
[现行代价文档](auto-layout-operation-costs.md)和
[校准研究](a5-vec-to-mat-calibration.md)记录实现和早期基线。

**决策。** 一个优化问题，两个目标后端各自的能力与系数。生产者可写出多种布局，
消费者可读取多种布局。实际生成中间副本时计入转换代价。由现有树宽动态规划
（treewidth DP）选择兼容的实现。

**固定边界。** 保持 `solver.cpp`、求解器头文件、树分解、搜索、目标函数、
同价处理、容量修复及其语义不变。保持分块、调度、同步、内存空间、数值语义
和外部契约不变。不新增编译阶段、公开选项、IR 类型、Python 绑定或类型桩。
AutoTileL0 联合选择和 FIXPIPE 融合另行处理。

## 哪些代价会影响决策？

对固定计算，最小化所选算子的代价与各独立物化副本的代价之和。保留现有调用次数、
复用、发射和稳态规则。从所有候选中减去相同的**有效**代价不会改变最优解。
保留绝对估计值以供诊断，避免负周期或人为改变计价基准。

| 示例 | `38d07a430` 的原模型 | 设计决策 |
| --- | --- | --- |
| 等长逐元素加法 | `extractor.cpp:3438–3474` 用最大元素数除以 Vec 吞吐率 | 等价实现可共用一个价格。实际执行有差异时才区分。 |
| 固定 L0 矩阵乘法 | `model.cpp:494–506` 按数据类型计算 K 块数和 16×16 输出块数 | 保留目标的 MAD 参数。操作数搬运在搬运算子处计费。 |
| Vec 物理转置 | `model.cpp:588–610` 将固定开销与读写字节数除以带宽所得的开销相加 | 合法的元数据视图代价为零。保留工作区和物理有效性检查。 |
| 直接写 NZ 与平坦布局生产者 | A5 分支比较完整路径，部分规则依赖列表顺序 | 分别计算各生产者实现的代价。对结果应用普通转换规则。 |

以上路径均在 `src/ir/transforms/auto_layout/` 下。按原默认系数，64×64 FP16 加法代价为
4096/128 = 32 周期，FP16 64³ MAD 为 21 + 4³ = 85 周期，物理转置为
2×8192/256 = 64 周期。数值仅用于解释计价，不代表目标实测或验收阈值。
改变各候选相同的加法代价无法改善选择。

## 目标契约

在 `LayoutCostModel::SetBackend`（`model.cpp:406`）一次性绑定现有
`AscendLayoutSpec`、`AscendL0Spec` 和 `AscendTargetSpec`。通用公式留在模型中。
吞吐率、指令能力和描述符限制位于目标实现
`include/pypto/backend/ascend/ascend_layout_spec.h` 和
`src/backend/ascend/ascend_layout_spec.cpp:139–403,737–764`。

| 契约 | A2/A3 · Ascend910 | A5 · Ascend950 |
| --- | --- | --- |
| 普通算子 | 现有 910 GM、L0、Vec、存储参数和 Gap16 NZ 寻址 | 现有 950 速率、字节步距寻址、跨步 Vec 支持和排空代价 |
| Vec → Mat | 保留现有降级和回退路径，包括实际副本。禁止引入 950 专属生产者或端点。 | 分别检查各端点。显式插入和非拆分 FIFO 在窗口允许时可接收平坦布局。拆分 FIFO 和拆分汇聚需要已证明合法的 NZ 步距。 |
| 物理支持 | 保留 910 原生转置、广播和存储约束 | 保留有效窗口、面板映射、拆分的两条通道、MX Right 方向和缩放分组、FIFO 预留及 UB 限制 |
| 缺少测量 | 根据 910 的参数给出有限解析估计 | 根据 950 的参数给出有限解析估计，覆盖未测布局 |

禁止按模型名、基准程序的特定形状、读取者数量或循环次数开关性能偏好。
形状、类型、扇出和循环次数可影响工作量、字节数、对齐、复用或合法性。
对保留的每项限制记录指令、语义或存储依据，并提供正反测试。审查
`nz_register_producer.cpp:596–655,760–811,1309–1379` 的加法 FP16 限制、寄存器宽度、
转换模式、输入来源和循环上限。单独检查 `NativeVecToMatPanelColumns`
（`ascend_layout_spec.cpp:161–169`）中的 FP16/BF16 映射，区分 MX FP8 Right。
缺少实测不能成为限制。若无法生成代码，保留可工作实现并指出缺少的降级能力。
证明覆盖更广范围后删除冗余限制，不能简单删除正确性检查。

## 在同一张图中表示生产者、重排与传输

考虑两个独立 Cube 消费者的前端片段。

```python
v = pl.col_expand_mul(a, scale)
m0 = pl.move(v, pl.Mem.Mat)
m1 = pl.move(v, pl.Mem.Mat)
y0 = pl.matmul(m0, b0)
y1 = pl.matmul(m1, b1)
```

目前 `extractor.cpp:4097–4168` 将组合实现绑定在搬运操作上。
`FinalizeSharedNativeProducers`（5958–6038 行）为部分共享场景复制生产者配置。
`operation_prices.cpp:707–719` 根据价格来源加上等价重排的代价。
在端点和生产者的证明允许时改为以下选择。

| 因子 | 输入 → 输出 | 负责的工作 |
| --- | --- | --- |
| 原生生产者 | Flat, Flat → Flat | 原生算术及正常输出写入 |
| 寄存器生产者 | Flat, Flat → NZ(p) | 实际寄存器实现，包括存储 |
| 物化转换 | Flat → NZ(p) | 每个独立物化副本一次 TMOV |
| 传输 | Flat 或 NZ(p) → Mat | 每次实际插入或 FIFO 传输及必要的局部工作 |

`p` 可以是普通步距或 RowPlusOne。直接写入完整替换原生实现。消费者所需布局与生产者一致时，
转换代价为零。平坦结果遇到 NZ 需求时产生打包操作。只有转换合法时保留原生生产者。
禁止为了启用融合写入而假设存在 NZ → Flat 反向转换。

下表采用固定步距、相同调用次数，数值为每次迭代的示例周期数。

| 两个读取者 | 包含存储的算术 | 副本 | 传输 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 平坦输出，打包一次并共享 | 32 | 48 | 2 × 32 | 144 |
| 寄存器生产者 | 50 | 0 | 2 × 32 | 114 |
| 存储代价更高的寄存器生产者 | 90 | 0 | 2 × 32 | 154 |

寄存器价格为 50 时直接写入胜出。仅改为 90 时选择共享重排。临界值为 80，同价时接受任一可行最优解。
若需要两个独立私有副本，原生路径为 32 + 2 × 48 + 2 × 32 = 192。
不同步距在可共享时每种所需表示计一次副本。两次推送仍为两次。跨循环复用应采用实际生产者和消费者调用次数。

### 用现有求解器编码

使用普通 `OperatorConfig` 输入和输出布局。按需保留现有源约束和存储字段。
下表各行描述传输的源操作数。插入操作沿用原来的操作数编号。

| 传输形式 | 必须由生产者提供 | `input_layouts[slot]` | 局部转换 | 执行传输的布局 |
| --- | --- | --- | --- | --- |
| 直接写 NZ | NZ(p) | NZ(p) | 无 | NZ(p) |
| 共享重排 | Flat | NZ(p) | 无 | NZ(p) |
| 私有重排 | Flat | Flat | (slot, NZ(p)) | NZ(p) |
| 直接传平坦布局 | Flat | Flat | 无 | Flat |

对耦合组以 `required_source_input` 和 `required_source_layout` 表达硬约束。
前两行即使执行布局相同也必须区分，只有直接写携带重写证明。
已打包的原始输入按普通兼容传输处理，无须重写生产者。
保留 `vec_to_mat_source`、写回绑定、`register_padding_begin` 与读取者计数，
维持其生命周期和代码生成语义。迁移后的值不设置 `preferred_shared_repack`。
该字段会触发求解器分组规则并在 `model.cpp:832` 抑制副本价格。
核对未修改的求解器在 530、666、920、2529–2584 行对这些字段的读取。

共享需要源支配使用位置、执行域兼容、中间无修改、放置合法且生命周期覆盖所有使用者。
分支局部转换保持私有。直接写需要结果的全部使用兼容，取各读取者可用步距的交集。
若剩余平坦布局使用无法满足则保留原生生产者。拆分汇聚保留两个通道的窗口和合并后的分配。
填充空间在实际生命周期内只计一次，与真实写入的字节数分开。保留跨迭代、别名、临时区与管道预留。

**可表达性验收。** 先追踪单读取者和共享原生生产者、显式插入、独立 VF 存储及拆分汇聚从 IR 到图再到写回的过程。
部分情形没有独立生产者节点。对已证明独占的不透明 VF，在其所属算子上用现有局部实现候选，
只计其拥有的工作。若独立因子会重复生产者或丢失生命周期，保留经验证的局部表达并记录准确边界。
禁止新增第二个优化器或静默丢失合法路径。可表达性测试失败时阻止该情形迁移，重新评审提取或降级设计，保持求解器不变。

## 最小定价接口

使用现有类型和提取时掌握的实现信息。下列内部 C++ 签名说明边界。
保留现有转换方法及具体的解析估价函数。

```cpp
// LayoutCostModel in include/pypto/ir/transforms/auto_layout/model.h
struct OperatorPrice {
  double cycles;
  double issue_cycles;
};
OperatorPrice EstimateOperatorCost(const LayoutProblemInstance& instance,
                                   const OperationNode& op,
                                   const OperatorConfig& config,
                                   const ImplementationFacts& facts) const;
double EstimateConversionCost(const ValueNode& value,
                              const LayoutSpec& source,
                              const LayoutSpec& destination) const;
```

这是内部草案。前置声明实例和局部信息，或将辅助函数留在 `operation_prices.cpp`。
提取时直接传入有类型的算子标识和已有降级信息。`ImplementationFacts` 表示按需借用的投影加载、
存储路径或 VF 计划视图。禁止增加注册表或持久的逐候选目录。`OperationNode` 只有名称，无法独立完成类型分派。
验证有无写回绑定时图代价一致。加载返回总周期和发射周期时在冻结后保留两者。
保留投影加载和拆分分区的局部信息。相同布局签名使用已有降级证明或小型实现标记。
避免字符串查找、并行目录和按价格来源决定行为。私有转换计在所属配置，共享代价计在值表。

```cpp
// Before, shared direct writers borrow a repack price (simplified).
if (cfg.vec_to_mat_price_source == VecToMatPriceSource::SamePitchNativeEstimate)
  cfg.op_cost_cycles += instance.EstimateConversionCost(value, flat, cfg.output_layout);

// After, freeze one implementation and its private work (pseudocode).
const auto core = model.EstimateOperatorCost(instance, op, cfg, facts);
cfg.op_cost_cycles = core.cycles;
cfg.issue_cycles = core.issue_cycles;
if (cfg.local_vec_load_layout)
  cfg.op_cost_cycles += model.EstimateVecAdapterCost(instance.values.at(op.output), cfg.output_layout);
for (const auto& [slot, dst] : cfg.local_vec_conversions) {
  const auto& input = instance.values.at(op.inputs.at(slot));
  cfg.op_cost_cycles += model.EstimateVecAdapterCost(input, dst);
}
```

消费者或可变加载处使用经局部验证的适配代价。`model.cpp:788–816` 中的共享边限制与生产者余量
无法判断私有临时区的可行性。图需求通过 `instance.EstimateConversionCost` 计价，保留覆盖规则。
新传输核心排除上面循环已计的私有副本。按实际操作数和执行次数对每个输入或输出适配器计价一次。
保留 `RepeatedCost` 和转换价格覆盖。示例假设私有适配每次调用执行一次，其他情况保留拆分或投影的实际调用规则。

普通操作沿用现有解析公式。寄存器降级根据代码生成采用的计划计算向量块、尾块、算术、转换及存储指令数。
打包用启动代价加读写总字节数除以有效带宽。传输使用现有传输、载荷和寻址代价。
即使未写填充通道也要预留空间。缺少独立数据时采用目标吞吐率估计。无法区分时保留同价。
每个合法候选须使用有限非负代价，满足 `0 <= issue_cycles <= op_cost_cycles`。

仅拟合可从独立测量识别的参数。整次调度差异可验证预测，不能单独确定存储指令代价。
原始证据、匹配和置信区间留在基准工具。跟踪相对代价和实际生成选择的变化。
流水线交互仍可能造成模型误差。

## 实施顺序和验收条件

每个工作包独立构建并通过测试后再继续。新旧结果分别存档，失败时按工作包隔离。
每次迁移前与维护者评审受影响的胜出路径断言（Python 向量测试 132–172 行与 C++ 阶段测试约 693、4056 行）。
保留语义和资源覆盖，修改期望前就替代测试达成一致。两套定价系统之间不保留永久运行时开关。

### S0 · 固定基线并验证编码

- 通过仅测试时使用的结构快照，记录两个目标在定价前后的图。
  `tests/benchmarks/auto_layout_solver.cpp:899–1126` 的 `--dump-parity` 仅展示最终图。
  改变速率后比较结构投影，另行通过前端生成 PTO 和辅助函数。记录输入哈希、合法配置、源约束、
  物理字节、有效代价、分配、PTO 与设备辅助函数。移除接口前列出现有强制选择、覆盖、转储及回放的所有使用者。
- 在 `tests/ut/cpp/auto_layout_pass_test.cpp` 和
  `tests/ut/ir/transforms/test_auto_layout_vector.py:132–210,308–342`
  加入双读取者示例与单读取者对照。用现有 C++ API 构造小图，验证 114 与 144 的选择、
  154 的反转、同价及 UB 紧张时带填充写入不可行的情况。用独立候选表核对最优合法代价。
- 迁移提取逻辑前证明现有 DP 能处理上述硬源约束和需求组合。所有求解模式均检查可行性和代价一致性。
  启发式算法无需达到 DP 的最优解。

### S1 · 分离目标合法性与估价（依赖 S0）

- 在上述目标规格和 `model.cpp:300–420` 分离能力与系数。逐项清点 `extractor.cpp`、
  `nz_register_producer.cpp` 和 `vec_to_mat_cost.cpp` 中的数据类型、形状、循环和扇出条件。
  将其归为语义、目标编码、物理资源、解析工作量或无依据的限制，删除最后一类。
- 在 `tests/ut/cpp/backend_extension_test.cpp` 验证独立构造后端、支持和不支持的端点、
  未见过的合法描述符及正反窗口。记录当前物化归属对证据的依赖
  （`vec_to_mat_cost.cpp:176–179,359`）。S1 记录依赖，在 S3–S4 随各组迁移原子移除。
  删除所有校准数据时，迁移组的合法选择、存储和强制输出必须不变，S5 前推广至全局。每次只改变一个物理因素。

### S2 · 简化普通操作定价（依赖 S1）

- 重构 `operation_prices.h:81–130` 和 `operation_prices.cpp:211–405`。
  对最终配置直接调用小型解析函数，替代提取与估价之间的公式和索引传递。
  保留加载、存储、行扩展、转置、别名和 MX Right，隔离尚未迁移的传输。使用下述顺序。
- 默认模式下与 S0 对比每个普通候选、有效转换、存储声明及生成操作。测试所有候选同时加常数、
  不同转置代价与共享副本只计一次。继续前解释任何差异。预期 910 选择不变。
  扩展 `test_private_transpose_price_uses_consumer_lifetime` 和 `local_vec_load_layout` 回归。
  共享副本受阻时，局部合法的转置仍可使用正常价格和私有临时区。两种操作顺序均保留 512 周期的适配代价。

**最终定价顺序。** 当前 `extractor.cpp:5911–6050` 先估价，再以先前最低价修正布局，
随后复制共享生产者并冻结价格。S2 保留原有回退以刻画基线。S3–S4 对每个迁移组依次执行以下步骤。

1. 处理修改、拆分及布局域约束。为声明布局的回退保留原降级方式及其自身事实。按合法性清理候选，与价格无关。
2. 一次索引遍历按值分组剩余读取者。求兼容步距交集，向生产者及其可选域加入已证明的 NZ 输出，
   再移除不匹配的直接读取变体。复查源约束并保留合法回退。步距集合固定时，分组对使用次数呈线性。
   禁止组合所有读取者选择或重复全量扫描 IR。测试 Flat → NZ 转换被禁止时，合法的直接 NZ 输出仍在可选域内。
3. 在创建后为每个保留实现计价，包括新 NZ 生产者与回退配置。不得继承被丢弃的最低价或复制的平坦布局价格。
   在同一次修改中对该组关闭旧排序、代理代价、对比覆盖和步距偏好。
4. 一次冻结并验证实例。测试被删除候选更便宜的回退、存储代价不同的直接写配置以及读取者缺少步距。
   在 S5 前移除普通算子的最低价回退，与 S0 基线核对变化。

### S3 · 将原生单读取者 FIFO 表示成因子（依赖 S2）

- 从非拆分 `tile.col_expand_mul` 开始，对所有支持的数据类型和尺寸使用相同证明。
  扩展到列加和类型转换，遵守实际数值约束。在 `extractor.cpp:4097–4168,5958–6038`
  生成前述生产者输出和传输需求。用组成部分估价替换 `vec_to_mat_cost.cpp:146–367` 中的组合路径代价。
- 修改 `writer.cpp:475–524,1847–1901,2390–2504`，读取所选生产者并只生成一次对应实现。
  尤其要替换 505 行的 `shared_readers != 0` 判定和
  `RewriteDirectTileProducer`（3045–3052 行）对单读取者输出必须平坦的假设。
  每个直接生产者绑定一次，验证所选 NZ 输出与目标步距及所有读取者一致。
  与 `nz_register_producer.cpp` 共享寄存器计划信息。检查原生实现恰有一次 TMOV、
  直接写无 TMOV、两种步距和固定传输次数。验证公开 DSL → AutoLayout → 混合降级 → 生成辅助函数。
- S3、S4 随各组迁移探针的报告和强制选择（`auto_layout_solver.cpp:442–459,995–1003`）。
  分列生产者配置、副本归属、传输代价和完整分配代价。覆盖价格必须指明组成部分且仅应用一次。
  拒绝语义含糊的旧覆盖。比较完整方案时施加路径约束，重新求解并核对写回。
  `CompareHandoffWithPeers`（570–588 行）固定其他选择后得到的局部冲突无法证明全局不可行。
  强制一个读取者并让另一个自由选择，再验证同值两个读取者强制不同直接写步距会被拒绝。

### S4 · 共享表示并保留协议（依赖 S3）

- 将相同编码扩展到完整读取者组和显式插入。再分别通过可表达性验收迁移拆分 FIFO、拆分汇聚及独立 VF。
  同步更新 `model.cpp:804–918` 和写回转换位置。禁止以测量证据决定能否共享。
- 测试两个和四个读取者、不同步距需求、别名、额外平坦使用、会修改输入的读取、嵌套循环、动态次数、
  部分窗口、调用次数不匹配及管道容量。每种物化都要测试错开的生命周期、容量刚好和少一个字节的情况。
  对照 `tests/ut/ir/transforms/test_expand_mixed_kernel_a5.py`，核对步距、槽位顺序、掩码、副本、同步和 UB。

### S5 · 移除专用选择和冗余定价机制（依赖 S4）

- 删除生产路径对 `VecToMatDeviceRanking` 的调用、64×144 偏好、48 次循环的对比值、
  普通配置投票与候选轮转。移除依赖价格的归属和共享重排代理。求解器读取的字段保持中性，保留物理能力检查。
- S0 的使用者完成迁移后移除 AutoLayout 决策对可选注册表的依赖。
  审查 `include/pypto/backend/common/operation_cost.h`、`src/backend/common/operation_cost.cpp`、
  `src/backend/ascend/pto_operation_cost.*`、`src/backend/ascend/910/backend_910.cpp:51` 和
  `src/backend/ascend/950/backend_950.cpp:56` 中的注册，以及 `CMakeLists.txt:483–484`。
  保留独立用户和公开兼容性。实验曲线对比移至探针或离线工具。
  记录废弃实验选项及替代方案。保留列表、强制选择、代价明细与生成 IR 回放。
- 迁移后删除无用生产代码。验证开启诊断不影响选择。保留所有正确性与资源测试。

### S6 · 验证泛化并校准系数（依赖 S5）

- 回放 64 个基线输入和新的独立程序。拟合前留出完整形状族、生产者类型、独立应用内核及消费者调度。
  测试相邻宽度、尾块、不同支持类型、新扇出、静态 47/48/49 和 63/64/65 次循环、符号边界及新的 GM 复用方式。
  这些条件仅用于测试。
- 先验证强制候选。核对数值、打包字节、保护区、协议及所选实现与生成实现的一致性。
  对同一输入比较默认编译器、旧编译器和经验证最快的强制方案。记录所选时间除以最快时间、配对 95% 区间、
  噪声对照、UB、可行性和编译耗时。复查 A5 Qwen `wy_fast`、`chunk_o` 及 910 原作者布局和加速案例。
  明确记录未覆盖的硬件。
- 计时前锁定容差与预测。调查相对原版的显著回退及新增不可行情形，解释并获认可后再发布。
  证据不足的结果保持未决。将结论同步到两种语言的算子代价和校准文档。

## 运行验收

在当前工作树中使用本地构建的扩展和运行时。

```bash
source .claude/skills/testing/load-env.sh
cmake --build build --parallel "$PYPTO_BUILD_JOBS" --target auto_layout_solver \
  pypto_core pypto_auto_layout_pass_test pypto_auto_layout_solver_test pypto_backend_extension_test
ctest --test-dir build --parallel "$PYPTO_TEST_JOBS" -R 'auto_layout|backend_extension' --output-on-failure
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python -m pytest -n "$PYPTO_TEST_JOBS" -q tests/ut/ir/transforms/test_auto_layout*.py \
  tests/ut/ir/transforms/test_expand_mixed_kernel_a5.py
probe=build/tests/ut/cpp/auto_layout_solver
"$probe" "$input" --backend a5 --dump-parity
"$probe" "$input910" --backend a2a3 --dump-parity
"$probe" list-vec-to-mat "$input"
"$probe" force-vec-to-mat-sites "$input" "$output" "$op_id=$route"
git diff --exit-code 5ce31d8c -- src/ir/transforms/auto_layout/solver.cpp include/pypto/ir/transforms/auto_layout/solver.h
```

`input` 和 `input910` 分别设为 950 与 910 的阶段前程序快照，`output` 设为新路径，
从 A5 列表选择 `op_id` 和 `route`。硬件工作与构建及编译器检查分开。
**每次设备运行**都要通过 TaskQueue 提交。

```bash
task-submit --list
task-submit --device auto --max-time 3600 --timeout 0 --run 'bash "$benchmark_driver"'
```

导出 `benchmark_driver` 指向准备好的验证脚本。通过 `TASK_DEVICE` 使用分配的逻辑设备。
禁止修改 `ASCEND_RT_VISIBLE_DEVICES`、嵌套提交或自行包装设备锁。
长任务拆为每段最多一小时。950PR 使用 Ascend950 ONBOARD 和 PYPTO 内存规划器。
每次研究记录编译器、扩展、运行时、PTO-ISA、PTOAS、SDK、固件和分配的卡。禁止直接访问设备。
