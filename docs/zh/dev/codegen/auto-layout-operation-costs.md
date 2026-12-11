# AutoLayout 算子代价

AutoLayout 将算子代价绑定到选定目标。后端可以提供按算子族和具体指令注册的估算器。
提取阶段保存物理操作数、lowering 方案和每笔代价的归属，并在可变 Vec 布局、
拆分 gather 和布局域确定之后冻结代价。求解器和 Vec 容量修复读取同一份冻结数据。

算子主体的代价按调用计入。局部转换仍由使用它的配置付费。共享转换按物化次数计费，
调用和复用规则仍归属于值。显式代价覆盖对可物化的转换保持优先。
缺少 lowering 信息或找不到匹配曲线时，保留分析估值和合法配置。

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
