# AutoLayout 算子代价

AutoLayout 将算子代价绑定到选定目标。后端可以提供按算子族和具体指令注册的估算器。
提取阶段保存物理操作数、lowering 方案和每笔代价的归属，并在可变 Vec 布局、
拆分 gather 和布局域确定之后冻结代价。求解器和 Vec 容量修复读取同一份冻结数据。

算子主体的代价按调用计入。局部转换仍由使用它的配置付费。共享转换按物化次数计费，
调用和复用规则仍归属于值。显式代价覆盖对可物化的转换保持优先。
缺少 lowering 信息或找不到匹配曲线时，保留分析估值和合法配置。

## Vec 到 Mat 的能力及价格覆盖范围

后端为每类端点分别声明普通 NZ、多一行 NZ 及平坦传输能力。显式 AIV 插入与未拆分 FIFO 分别验证。拆分 FIFO 验证两个 lane 的窗口。拆分聚合负责自动调整 IR，并与最终执行传输的拆分 FIFO 核对可用间距。寄存器生产者发现独立于价格，检查生产者支持的类型、地址映射和使用模式。相同的逻辑候选还须通过端点检查。这些原生路径仍覆盖 FP16 和 BF16。MX FP8 传输另有独立能力。

每个整字节原生面板包含 `32 / dtype.GetByte()` 列。短的单面板 ND 插入即使无法组成 NZ 分块，也可能合法。提取器先检查分块几何条件，再构造 NZ 块，并分别记录获准的重排间距。存储验证也检查目标和已知的几何条件。

校准协议和配置键保持原样。缺少组件价格或实测曲线时，合法的实现和间距仍然可用。寄存器路径没有匹配组件价格时，使用相同间距的解析估计。独立的整条路径测量仍可用于同价排序。对于整条路径的测量，现有价格规则仍可能把调整代价计入单个消费者或在多个用法之间共享。

FP16 64×64 列乘探针在动态迭代次数和 15、16、64、65 次迭代下，均保留普通及填充重排与普通及填充直接写入四种实现。当前顺序偏好适用于 16 和 64 次迭代。在 48 次迭代下，宽度 144 与 160 也保留四种实现。实测曲线截止于 144，因此 160 的用例使用估计。这些界限描述覆盖范围，编译器沿用现有系数。

## PTO-ISA 拟合范围

| 目标 | 探针支持的算子族 | 匹配条件 |
| ---- | ---------------- | -------- |
| A5 | 稠密逐点运算 `TADD`、`TMUL` 和 `TEXP` | 输入和输出描述匹配，且能确定 VF 是否逐行迭代 |
| A5 | `TCOLEXPANDMUL` | 全宽数据和匹配的单行广播输入，且存在生成的循环形态对应的曲线 |
| A5 | `TCVT` | 源和目标的物理形状、类型、舍入及饱和模式匹配 |
| A5 | `TTRANS` | 存在对应源和目标步距的稠密 scatter 方向 |
| A2/A3 | `TMUL` 和 `TEXP` | 全窗口稠密 FP16 或 FP32 tile，且满足固定版本的宽度条件 |

快照来自运行时固定的 PTO-ISA 版本。A5 上 FP32 列广播乘法在 16×64 和 32×32
的代价不同。`wy_fast` 的多行 FP16 指令逐行迭代，固定版本中的 FP16 曲线覆盖另一种实现。
MTP 的原生 `TCVT` 采用 RINT 和关闭饱和，固定版本中对应的 BF16 目标曲线要求开启饱和。
有实际工作的指令若计算出零周期，估算结果无效。

运行时修改有效形状后，该 Vec 存储及其别名的原有效窗口不再可证明。
尚未 lower 的多级软件流水可以改变实际发射的有效列类型。这两种情况都使受影响的原生
查询因 lowering 信息不足而回退。

编译器默认目标函数使用原有分析估值。启用可比较代价实验后，只有在同一算子的所有
合法配置共享比较依据，且没有融合生产者候选时，才替换原生算子主体代价。
共享转置只有在两个方向都有可比较的曲线时才替换。局部转换仍保留原价，探针显示其影子结果。

## 拆分 FIFO 步距

已测量的 FP16 拆分 gather 顺序比较两个原生重排方案。它要求稠密 FP32→FP16
RINT/OFF 转换、64×128 Vec 分片和 128×128 NZ Mat 目标，生产者和 gather
位于同一执行域且调用次数相等。两个原生重排的代价相等时，优先考虑多一行的 NZ。
该顺序来自 Ascend950PR 上的整叶配对测量。寄存器写入、显式校准覆盖和容量约束各自生效。

## 复现探针和一致性检查

启用单元测试后，在已有构建目录中构建 `auto_layout_solver`。输入是 AutoLayout 之前
序列化的 IR。诊断行以算子及候选下标，或值及有向布局对作为标识，并显示物理操作数、
归属、证据、曲线版本、原价、影子价格和实际价格。

```bash
cmake --build build --target auto_layout_solver --parallel 2
build/tests/ut/cpp/auto_layout_solver before.msgpack --backend a5 --dump-operation-costs
build/tests/ut/cpp/auto_layout_solver list-vec-to-mat before.msgpack \
  --apply-comparable-operation-costs --write-priced-ir after.msgpack
```

维护时使用本地 PTO-ISA 检出目录，版本为 `01439aa71c1affc1751d60efa55324978bcfc533`。
生成脚本校验运行时 pin 及相关数据表和匹配逻辑的源文件摘要。普通源码和 wheel 构建
直接使用仓库中保存的快照。可选对照测试需要支持 C++23 的主机编译器及两个上游生成头文件。

```bash
python scripts/generate_pto_operation_costs.py --check "$PTO_ISA_CHECKOUT"
python "$PTO_ISA_CHECKOUT/include/pto/costmodel/a5/formula_costmodel/gen_formula_params_header.py"
python "$PTO_ISA_CHECKOUT/include/pto/costmodel/a2a3/formula_costmodel/gen_formula_params_header.py"
cmake -S . -B build -DBUILD_TESTING=ON -DPYPTO_PTO_ISA_COST_REFERENCE="$PTO_ISA_CHECKOUT"
cmake --build build --target pypto_pto_operation_cost_reference_test --parallel 2
ctest --test-dir build --parallel 1 --output-on-failure -R 'pypto_pto_operation_cost_.*_test'
```

省略 `--check` 可重新生成仓库中的系数子集。更新 pin 时，复核匹配条件，更新源文件摘要，
并运行差分一致性检查。

### 比较编译器版本

每个版本使用相同的优化前输入、后端和计价模式。

```bash
build/tests/ut/cpp/auto_layout_solver before.msgpack --backend a5 --dump-parity \
  --time-parity --write-priced-ir selected.msgpack > parity.tsv 2> timing.tsv
```

`--dump-parity` 输出确定性的 TSV 记录，每种记录均有以 `#` 开头的表头。
其中包含有序配置、全精度代价及内含发射代价、私有转换、求解器选择、共享转换、
目标分项和 Vec 容量。`--time-parity` 将提取与求解耗时写入标准错误流。
默认运行 DP、贪心、贪心 FM 和自动选择。`--solver-mode auto` 可限制为单个求解器。
写回使用所指定的求解器，运行全部求解器时使用自动选择。请使用新的输出路径。
受阻结果在 TSV 中保留临时赋值和原因，跳过序列化。DP 超出限制时可能被拒绝且没有赋值。
读取输出文件前应检查 `result` 状态。

分别比较默认、`--shadow-operation-costs` 和 `--apply-comparable-operation-costs`
三种模式。容量测试可用 `--vec-capacity-bytes` 调低区域上限。

### 解释 A5 的交接决策

```bash
build/tests/ut/cpp/auto_layout_solver explain-vec-to-mat before.msgpack \
  --write-priced-ir after.msgpack
```

解释模式使用独立且顺序稳定的 TSV 格式。在构建算子前发现的交接也会记录，因此即使没有
对应的求解配置，也能报告方案缺失的原因。现有 `list-vec-to-mat` 的格式保持不变。
`legal-estimate` 表示合法方案采用解析估算或外推价格。可从 `price_source` 和
`objective_tiebreak` 查看其依据。容量或代价原因固定其余位置已选定的布局与配置，
再比较当前候选。`--vec-capacity-bytes` 可以限制探针中的各 Vec 区域容量。
`--apply-comparable-operation-costs` 启用与实际降级匹配的可选代价来源。

`verified-ir` 在写回后的 IR 中校验交接和实际步距，或校验 MX 的 Mat 搬运、转置视图与
Right 搬运之间的连接。后续降级与可执行文件仍需单独检查。`backend-or-baseline` 表示
选中了无需原生改写的既有路径。`blocked` 表示求解结果未通过写回检查，探针不会输出
改写后的程序。

在 A5 上，位于独立 AIV 循环的成对 MTE2→V flag 会关闭整个 Vector 函数的 PTOAS 自动
同步。编译结果缺少通常的 MTE2→V、V→MTE3 依赖及复用栅栏，因此与 AIV 交接位于同一
核心的手动 flag 仍会禁止改写。仅当全部 flag 都是顶层专用循环中相邻、静态、明确归属
Cube 的配对，且没有其他显式流水控制时，才可选择普通生产者的步距。交接必须是目标受
支持、全尺寸静态、单次使用且未拆分的 Vec→Mat 搬运。此时混合核展开保留相同的 Mat
槽位、pop 描述符及 Cube 消费顺序。用 64×64 FP16 编译检查时，Cube 专用的 MTE2→MTE1
配对保留了 AIV 栅栏，Cube 二进制一致。MX 视图、寄存器写入改写、显式与拆分交接
仍受手动同步保护条件约束。

### 查看跨核管道存储

```bash
build/tests/ut/cpp/auto_layout_solver explain-vec-pipe before.msgpack
```

对于已证明的未拆分片上管道，AutoLayout 与混合核展开使用相同的双向传输盒最大值、
传输深度和本地深度。生产者步距的调整与 MX 右操作数描述符转置均保持有效载荷字节数。
每个消费侧使用相同大小的槽位构建一个环形缓冲区。C2V 占用 Vec，V2C 占用 Mat。
Vec pop 及其视图借用环形缓冲区的存储。若能确定消费侧，显式预留用包含基地址的对齐
末端计算。无法确定几何的拆分或隐式传输显示为 `unknown`。

`vec_peak_bytes` 是求解器的活跃区间峰值估算，包含环形缓冲区、物化副本、私有工作空间
和填充。后续内存复用可让多个值共享缓冲区，因此估算超限不足以判断现有分配失败。
`vec_min_bytes` 单独报告下界，包含预留、已证明存活的 Vec 分配，以及后端要求同时存在
但互不重叠的分配。依赖布局
的转换超限时，求解器会尝试其他配置。若共同下界超过 Vec 容量，则以 `proven-overflow`
拒绝写回；只输出标准输出的 `list-vec-to-mat` 仍可显示求解器的暂选结果。最终容量由实际
分配器决定。

A5 上的 DeepSeek 索引器在 N=128 时使用 131,072 字节的 C2V 环形缓冲区。模型峰值
263,168 字节高于上限，而实际 PyPTO 分配占用 231,232 字节。N=160 时，163,840 字节的
环形缓冲区和 BF16→FP32 转换所需的独立缓冲区已至少占用 286,720 字节。所选路线在
分配记录中占用 287,648 字节。两种 N=160 右操作数路线具有相同的下界，均超过
245,760 字节的 Vec 容量。

<a id="proposed-revision-of-autolayout-pricing"></a>

## 算子计价架构 {#operator-pricing-architecture}

AutoLayout 根据物理操作数为每个算子选择合法实现。
[A5 调研结论](auto-layout-implementation-plan.md#which-findings-belong-in-autolayout)
固定每个值的存储空间、每个建模算子的单输出约束、调度、同步和 L0 分块。
求解器使用数值代价，提取阶段管理计算代价所需的信息。

### 为什么从行广播开始？

在 `69912240a`，后端的可选查询已能看到各个保留配置的布局。但在收集算子代价时，
旧版 `extractor.cpp` 为整组配置记录了同一个解析主体代价。

```cpp
pricing_->RecordCore(op_id, rhs, std::move(slots), configs.front().op_cost_cycles,
                     !pending_pipeline_lowering_);
```

随后 `operation_prices.cpp` 在候选总代价上加
`estimate.cycles - record.legacy_cycles`，以替换主体代价。各候选的解析主体代价
相同时计算正确。假设两者分别为 64、48，要把第二个主体替换为 40，结果会变成 24。
调换顺序后，误差会转移到另一个候选。现在替换时使用各候选自己的解析主体代价。

在 A5 Qwen `gdn_layer` 的输入记录中，`chunk_o.op_185` 对 64×128 FP32
矩阵执行 48 次 `tile.row_expand_add`。两个配置均保留下来，均未命中实测模型，
每次调用的解析主体代价都是 64 周期。归档中所选的 `TROWEXPANDADD` 使用紧凑列。

| 第二个操作数 | 逻辑形状 | 物理形状 | 额外开销 |
| --- | --- | --- | --- |
| `ColMajorFlat` | 64×1 | 64×1 | 无 |
| `RowBcastFlat` | 64×1 | 64×8 | 一次可共享的扩展和 2,048 字节 Vec 存储 |

默认仍为 64 和 64。**合成测试**将紧凑、已扩展两种主体代价分别设为 20 和 12，
共享扩展代价为 12。单次调用省略公共开销后，一个读者选择紧凑列（20 对 24），
两个读者选择扩展列（40 对 36，混合为 44）。写回时应只物化一次
`tile.row_expand`，复用同一个 SSA 结果。两次私有扩展合计 48，会逆转决策。

### 代价归属和求解器契约

| 工作 | 计费位置 | 防止重复计费 |
| --- | --- | --- |
| 算子主体 | 每次调用所选实现计一次 | 仅替换对应主体，保留零代价视图。 |
| 私有适配 | 每次使用时由执行该适配的配置承担 | 保留局部输入转换和加载的原生输出。重排转为私有时移除共享计费。 |
| 共享转换 | 在合法复用范围内按值和目标布局计一次 | 使用 `EstimateConversionCost` 和现有调用次数乘数。保留可物化检查及自定义覆盖优先级。 |
| Vec→Mat | 每次实际传输 | 两个读者共享一份打包结果仍有两次传输。拆分 FIFO 保留各通道的传输代价。 |
| 独占寄存器写入 | 公共生产者代价加现有路线相对代价 | 整条路线的差值不能给出单指令延迟。保留未拆分路线的非负归一化。 |
| 共享寄存器写入 | 转换计价后由生产者因子承担一次相同步距的估计 | 直接写入不再独立重排。每个读者仍承担传输代价。 |

例如，公共乘法为 100，私有重排为 60，传输为 20，原生路线合计 180。
直接写入的乘法若为 130，合计为 150。其交接只承担 30 的差额及 20 的传输。
这些是独占且执行频率相同时的合成周期数。

每个配置冻结有限、非负的总代价和其中包含的发射代价。
`OperatorConfig::RepeatedCost` 继续使用
`effective * total + (invocations - effective) * issue`。
总代价 100、发射代价 4、调用八次、有效调用两次时结果应为 224。
`OperatorCostMultiplier` 和 `ConversionMultiplier` 保留在 `model.cpp`。
`IndexedProblem`、容量修复及独立目标重算必须一致，搜索期间无需查询 IR 或后端。

### 从算子到求解器代价

以下路径相对 `src/ir/transforms/auto_layout/`。解析公式描述实现，
后端实测模型为匹配的指令或路线提供可选证据。两者均不改变合法性。

1. **枚举。** 在 `extractor.cpp` 中为算子绑定带类型的 `AnalyticalFormula`，
   各配置共享不变工作量。每个候选携带布局、源约束及实现细节。
   即使外部布局一致，`RhsTransposeRoute` 也能区分物理 Vec 转置和 Mat 视图。
   加载时 `ResolveLoadAddressing` 判断合法性并确定 NZ 突发次数。
   投影源和传输分区可能与求解器的分配形状不同，其描述符须保留到计价结束。
2. **解析局部变化。** 底层存储必须保留布局时，记录私有适配的几何信息。
   用 `ExecutionInputLayout(slot)` 取得指令实际消费的操作数布局，
   用 `local_vec_load_layout` 取得加载的原生结果布局。
   `FinalizeSplitGathers` 替换通用汇聚时也要替换其公式。迁移中曾因保留旧公式
   覆盖路线代价，导致 `chunk_o` 和 `chunk_h` 切换到直接写入。
3. **求值。** `extractor.cpp` 的 `FinalizeOperationPrices` 调用 `operation_prices.cpp` 的
   `EvaluateAnalyticalPrices`，先计算一次不变工作量，再逐个实现计价，
   按操作数顺序加上私有适配代价。关闭诊断也执行此步骤。
   `EstimateVecAdapterCost` 在执行指令处为已验证的私有适配计价，求解器在该处检查容量。
   只有共享转换使用生产者复制位置的可用字节数。例如，对 64×256 FP32 私有转置，
   只要另一个分块在转置前结束使用，将其最后一次使用移到源定义之前或之后，
   适配代价均为 512 周期。清理前需计算总代价，
   使声明布局的回退方案保留过滤前最小值，无有限值时取零。
   回退方案没有确定的原生实现，不可套用已删除候选的拟合数据。
   共享原生生产者的克隆需要单独绑定。
4. **处理证据。** 启用诊断时，过滤期间每个配置都保留自己的主体价格。
   临时 `price_recipe_index` 标识主体或交接记录，传给求解器前清除。
   复用 `OperationCostRegistry` 查询可选的指令估计。排除工作区操作数，
   保留有效范围、步幅、类型、舍入、饱和及行循环信息。影子模式只报告。
   可比模式要求候选全覆盖、组件范围、共同比较基准非空、周期和内含发射代价有效，
   且没有融合候选。未命中时整组保留解析代价。
5. **冻结共享代价。** 平坦转置要求双向匹配。在合法转换上自定义覆盖保持优先。
   转换价格就绪后再计算共享寄存器写入。
   `OperatorCostMultiplier` 和 `ConversionMultiplier` 保留在 `model.cpp`。
   求解器、容量修复和独立目标重算使用相同的总代价。

**A5 交接。** `vec_to_mat_cost.cpp` 的 `PriceVecToMatRoutes` 需要完整候选集及
强制和覆盖设置。它为同价项排序，也可能决定共享步距。在借用的站点及候选描述符
有效时保存自有的 `VecToMatCost` 结果。路线已包含的私有重排无需再收适配代价。
可变存储清理时转为私有的重排在原路线总价之后加一次。拆分直接路线保留独立的通道
传输代价。整条路线的排序与组件价格替换保持独立保护条件。

### 回归检查

| 工作包 | 测试保护的行为 |
| --- | --- |
| P1.0 | `--dump-parity` 记录全精度价格、赋值、转换归属、容量和拒绝原因。另行记录耗时。 |
| P1.1 | 重排和裁剪保留 64/48 这两个不同主体价格。将 48 替换为 40，另加 7 的私有适配后得到 47。清理后 4×8 载体保持四周期基线。 |
| P1.2 | 逐元素、类型转换、广播、归约和视图公式保持原计算顺序。覆盖零代价视图、局部 VBRcB、工作区排除、拟合缺失、证据不兼容和融合候选。 |
| P1.3 | 拆分 NZ 加载保留内含发射周期。MX 右操作数各方案保持不同临时空间及价格。投影权重和附加存储保持原有源与目标几何。 |
| P1.4 | 显式插入、未拆分 FIFO、拆分 FIFO 和拆分汇聚保持实际传输次数。检查共享和私有重排、寄存器写入、强制子集及仅填充溢出。 |
| P1.5 | 检查全部公式绑定并重跑求解、存储、写回和生成代码比较。 |

`tests/ut/cpp/auto_layout_solver_test.cpp` 穷举切换案例，对比精确 DP、索引代价和
独立重算代价，测试 2,047 和 2,048 字节的转换余量。
`tests/ut/cpp/auto_layout_pass_test.cpp` 使用局部不可变 FP32 `row_max` 列，
让同一作用域内的一次或两次加法结果均存活且调用次数相同。
以同一基准注册 `pto.trowexpandadd` 的合成组件估计，并在 A5 提取前设置以下字段。

```cpp
model.vec_row_expand_issue_cycles = 8;
model.vec_elements_per_cycle = 128;
model.use_comparable_operation_costs = true;
```

A5 上 `EstimateVbrcbCost` 返回零，扩展代价为 `8 + 64 * 8 / 128 = 12`。
默认发射代价 4 会使单读者两种路线打平。写回检查要求两次扩展加法使用同一 SSA 值。
不同解析主体代价的独立测试可发现误用首个候选价格的问题。

### 回放和校准边界

**P1.0 基线。** 在 `69912240a` 上加入探针后的全精度回放覆盖 20 个模型及对照输入、
五个索引器宽度（32、64、96、128、160）、重排的 N=128、 A2/A3 手写的 ND↔DN 两个转置、
15 次迭代的 A5 显式四读者插入、33 个原生生产者、同步及 MX 案例和两个局部窗口。
64 个输入在每种计价模式下共有 2,736 个配置。两次运行的 192 份输出和可用的自动写回
均一致。独立累加所选配置及转换代价，四种求解模式均能复现所报告的目标值。
每种计价模式都有 63 个可行输入和一个受阻索引器。可比计价改变了65 项
候选总代价，所选配置保持不变。

本机归档的 `build_output/operator-pricing-baseline/p10/` 目录包含 `inputs.sha256`、`record.txt`、`replay/` 下的完整输出、
`forced/` 下的 78 个强制结果及 `codegen/` 下的代表性 PTO 和内核源码。
检出版本为 runtime `9302b0346`、PTO-ISA `01439aa71`、PTOAS 0.80 和
PyPTO-Lib `77d40edbc`。这些数据仅比较编译结果，不能从模型周期推断设备耗时。

**阶段 1 验收。** 在相同的 64 个输入上，最终编译器的 192 次回放均与 P1.0 基线一致。
比较项包括全精度候选价格、内含发射代价、配置顺序、赋值、转换归属、目标分项、
建模峰值、容量结果、诊断和可用的自动写回。超出容量的索引器仍被拒绝。
78 个强制路线结果也保持一致。生成代码比较覆盖普通显式插入、`wy_fast`、`chunk_o`、
十个强制变体、A2/A3 两个手写转置方向及 15 个权重投影和循环案例。
强制变体确认显式插入在四次写入之间共享一次重排。
寄存器直接写入在 `wy_fast` 中省去两次重排，在 `chunk_o` 中省去一次。

最终运行通过全部 10 个 CTest 和 287 个 AutoLayout 及 A5 混合内核展开 Python 测试。
38 个 PTO 文件和 23 个生成的内核 C++ 文件逐字节一致。

本机 `-O0` 构建的两轮默认模式回放中，提取总耗时从 336–341 毫秒变为 341–342 毫秒，
自动求解总耗时从 46.0–46.3 毫秒变为 46.6–47.1 毫秒。
这些在共享主机上分别进行的测量用于检查明显退化，小幅差异尚无定论。
本机 `p15/` 归档保留最终输出及生成源码。回放及比较脚本位于归档的 `tests/benchmarks/` 目录。

**阶段 2** 为特定 64×144 FP16 生产者增加了[实测 FIFO 偏好](a5-vec-to-mat-calibration.md#fp16-fifo-calibration)。
全部四条路径的价格与共享转换代价均保留。探针将 `padded-register` 与解析价格分开报告。
MTP 关闭饱和的转换及多行 FP16 算子曲线未命中时仍使用回退估计。
