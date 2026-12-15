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

校准协议和配置键保持原样。缺少组件价格或实测曲线时，合法的实现和间距仍然可用。寄存器路径没有匹配价格时，使用相同间距的解析比较，不接收实测速度偏好。对于整条路径的测量，现有价格规则仍可能把调整代价计入单个消费者或在多个用法之间共享。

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

## AutoLayout 代价模型修订提案

本节是迁移计划。前文描述当前行为。保持布局优化目标、求解器和写回接口稳定。
本次仅处理布局选择及实现这些布局的方式，固定调度、流水线和 L0 分块。

### 每笔代价归谁？

| 工作 | 目标函数中的归属 | 示例 |
| ---- | ---------------- | ---- |
| 算子主体 | 每个算子选中的一个配置 | 采用特定输入输出布局的乘法 |
| 私有输入或输出转换 | 执行该转换的配置 | 每次读取可变数据时重排 |
| 共享转换 | 在复用范围内，每个值和目标布局组合物化一次 | 两个用户读取同一份打包结果 |
| Vec 到 Mat 传输 | 每次交接 | 两个用户仍需两次传输 |
| 融合生产者的差额 | 以公共生产者代价为基准，在独占交接处计一次 | 生产者直接写入带填充的 NZ |

用一个假设的单用户例子固定行距和传输。平坦布局乘法用 100 周期，私有重排用 60，
传输用 20，原生路径合计 180。直接写 NZ 的乘法若用 130 周期，合计为 150。
如果生产者已计入公共的 100 周期，直接写路径的交接处只计 30 加 20。
如果直接写乘法用 170 周期，原生路径以 180 对 190 胜出。上述数字用于验证计费。
只测量整条路径的差额无法确定各组件的延迟。

### 拟议的内部接口

目前 `src/ir/transforms/auto_layout/extractor.cpp` 为整个算子记录一个分析模型的
主体代价。简化后的调用如下。

```cpp
pricing_->RecordCore(op_id, rhs, std::move(slots), configs.front().op_cost_cycles,
                     validity_lowering_known);
```

将该共享标量改为每个候选配置的实现方案。可选估价继续使用
`include/pypto/backend/common/operation_cost.h` 中的 `OperationCostQuery`、
`OperationPriceAttempt` 和 `OperationCostRegistry`。以下草案位于提取器旁的
`operation_prices.h`。

```cpp
struct CandidatePrice {
  double core_cycles;
  double private_input_cycles;
  double private_output_cycles;
  double handoff_cycles;
  double issue_cycles;  // Already included in the total.
};

CandidatePrice PriceConfiguration(const LayoutCostModel& model,
                                  const OperatorConfig& config,
                                  const PricingRecipe& recipe);
```

`PricingRecipe` 标识实现方式、操作数槽位、分析模型工作量及独占生产者绑定。
剪枝和重排时让方案跟随候选配置。可变布局及拆分 FIFO 清理完成后再确定物理操作数。
延迟估价使用稳定的值标识或自持有的数据。当前 `VecToMatSite` 使用借用的引用，
`VecToMatCandidate::stores` 使用借用的指针。

在写入最终代价之前，按组处理可比较的候选方案。探针应能读取来源、适用范围、
未命中原因和比较基准。前四项之和写入 `op_cost_cycles`，保留 `issue_cycles`
供 `RepeatedCost` 使用。共享转换仍通过 `LayoutProblemInstance::EstimateConversionCost`
计价。求解器、容量修复和目标函数重算必须使用相同的价格。详细诊断保持可选，
一次遍历即可为所有实现方案建立索引。

### 实现顺序和验收条件

下文源码路径相对于 `src/ir/transforms/auto_layout/`，行号基于 `c9d5612` 的工作树。

1. **记录基线。** 使用 `tests/benchmarks/auto_layout_solver.cpp`（第 62 和 476 行）
   分别以默认、诊断和可比代价模式重放相同的优化前输入。保存工作树差异（含新增源码）
   和工具链版本。记录合法候选、顺序、代价、选择结果、UB 峰值和生成代码。
   覆盖 A2/A3 手写布局、A5 的 `wy_fast`、`chunk_o`、MTP 以及多用户显式插入。
   开启诊断必须保持默认选择不变。
2. **先迁移一个算子族。** 在 `extractor.cpp`（3998、4359、4408、5407、5528）
   和 `operation_prices.h/.cpp`（RecordCore、FreezeOperator、Freeze）中分离
   必需的分析估价和可选的曲线采集。从 `tile.row_expand_add` 开始，紧凑和展开输入
   保留现有的相同基础估价。测试估价器必须能独立改变任一配置的价格。移除早期估价前，
   为 `SanitizeInstanceInvariants`（5104）生成的回退配置明确指定基线方案。
   与步骤 1 对比。
3. **迁移其余估价。** 按族迁移逐元素、类型转换、归约、转置、加载、移动、存储和
   矩阵乘法，保留现有公式。清理时（2664–2681）记录私有转换，最终定价时只计一次。
   在 `model.cpp`（282、832）中保留发射和调用次数的缩放、合法的转换覆盖及复用规则。
   曲线未命中时保留分析估价。保留合法的零代价视图。各族验证一致后删除旧的内联计算。
4. **接入 A5 生产者。** 在 `extractor.cpp`（3592–3635）和 `vec_to_mat_cost.h/.cpp`
   （ApplyProducerContrast、PriceVecToMatRoutes）中保留已有布局、重排和寄存器写入
   三类方案及其行距和协议。保留直接写入条件、来源约束、平局顺序和填充分配的生命周期。
   成组保留校准比较。避免重复收取重排代价或只为融合比较中的原生算子主体重新定价。
   对照选中方案检查 `writer.cpp`（483、1831）。若要支持任意用户共享 NZ 结果，
   需另行证明别名、生命周期和共享语义。
5. **单独评估校准。** 各基线模式验证一致后再改变价格。新增曲线需核对生成的操作数、
   数据类型、饱和模式和行循环。未匹配的 MTP 和 `wy_fast` 继续使用回退估价。
   对选择发生变化的案例预先记录预测，检查强制方案。所有设备工作均通过 TaskQueue。
   使用新输入验证输出和保护区，再报告选中方案耗时与最快合法方案耗时之比、
   配对不确定性和 UB 峰值。分别报告选择不变的情况和实测提升。

扩展 `tests/ut/cpp/auto_layout_pass_test.cpp`（309、2522），覆盖不完整的曲线组、
候选重排、私有转换和上述假设的胜负反转。在 `tests/ut/cpp/auto_layout_solver_test.cpp`
（534、1127、1193、1536）中检查单份共享副本、多次传输、调用次数及仅排除填充方案的
UB 上限。用枚举重算小规模目标。运行变换、求解器和后端扩展的 CTest 以及
`tests/ut/ir/transforms/{test_auto_layout_vector,test_expand_mixed_kernel_a5}.py`。
确认所选位置的原生路径重排一次、直接写入路径无需重排。重放期间跟踪编译时间和候选数量。
