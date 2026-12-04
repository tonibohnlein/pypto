# A5 Vec-to-Mat camodel 校准

在 `Ascend950PR_9599` 的软件 camodel 上运行，使用零张物理卡。准备、采集、检查和打包合计最多四小时。本次运行验证 A5 片上 Vec-to-Mat 数据传递，实测结果不能直接作为设备运行时间或 AutoLayout 代价表的验证。

## 运行

使用候选 PyPTO checkout、`runtime/pto_isa.pin` 指定的干净 PTO-ISA checkout，以及包含 950PR camodel、BiSheng 和 `llvm-objdump` 的匹配 CANN 安装。另需 CMake 和 Python 3.10+。启动器参考了 `full-layout-sweep-shardB-broadcast-witness-prod-910b2-20261130.tar.gz` 中的 `raw/camodel/a5mix` 示例。运行当前 checkout 无需该归档。

从候选仓库根目录执行。将 `CANN_SET_ENV`、`PTO_ISA_CHECKOUT` 和 `CAMPAIGN_OUTPUT` 设为模拟器主机上的路径。输出须使用磁盘上的新目录。如果环境准备已消耗部分时间，相应降低 `--budget-minutes`。

```bash
source "$CANN_SET_ENV"
source tests/benchmarks/a5_vec_to_mat/sim_env.sh
python -B tests/benchmarks/a5_vec_to_mat/self_check.py
python -B tests/benchmarks/a5_vec_to_mat/sweep.py --plan
python -B tests/benchmarks/a5_vec_to_mat/sweep.py \
  --pto-isa "$PTO_ISA_CHECKOUT" \
  --out "$CAMPAIGN_OUTPUT" \
  --budget-minutes 240 --package-minutes 30
```

采集器在启动前检查软件 camodel 运行时链接。交付物保存工具版本、构建和启动命令、源码和二进制哈希、PyPTO 和 PTO-ISA 版本、分核反汇编、原始周期记录和 JSON 回执。`--gate-only` 仅验证 16×16 和 32×128，覆盖两种数据类型和两种协议。可用 `--objdump` 指定工具路径。如果 SDK 改变指令拼写，可依据实际反汇编设置 `--dma`、`--vec` 和 `--cube`。采集器保留这些规则，并将缺少指令或分核证据的实验标记为未验证。

## 编译器生成路径验证

计时采集使用手工固定的 PTO-ISA 实现。独立的编译器见证脚本 `compiler_witness.py` 使用候选 Python 扩展、PTOAS 和同一 checkout 的 `auto_layout_solver` 构建目标。将 `CAMPAIGN_BUILD` 设置为磁盘构建目录，并依据模拟器主机设置 `BUILD_WORKERS`。

```bash
cmake -S . -B "$CAMPAIGN_BUILD" -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$CAMPAIGN_BUILD" --target pypto_core auto_layout_solver --parallel "$BUILD_WORKERS"
export PYTHONPATH="$PWD/python:$PWD/runtime:$PWD/runtime/python:${PYTHONPATH:-}"
NATIVE_SOLVER="$CAMPAIGN_BUILD/tests/ut/cpp/auto_layout_solver"
```

通过 `--solver "$NATIVE_SOLVER"`、`--pto-isa` 指定工具，通过 `--protocol`、`--force-route`、`--dtype`、`--rows` 和 `--cols` 指定实验。两个协议和两种数据类型均在 16×16、32×128 上比较三条路径。宽块的直接路径应在生成代码前报告 `expected_rejection`。脚本通过候选 AutoLayout 的原生接口选择路径，运行正常下游 passes 及 PTOAS，检查生成的布局和指令，并使用精确的列置换乘法进行 camodel 验证。显式 AIV 路径还回读 Mat 字节及保护区。所验证的 FIFO 使用 unsplit。行切分和列切分属于独立的回退路径。准备和见证运行也计入四小时预算。

## 路径及正确性

直接路径要求平铺行优先源和目标 Mat 父块均为 16 列。普通 NZ 路径用 `TMOV` 生成 Vec NZ，再复制到 Mat NZ。RowPlusOne 路径在每个 Vec NZ 列面板加一行 32 字节填充，复制到 Mat 时跳过填充。

显式路径在 AIV0 上执行 `TINSERT`，通过不同的块内标志逐个向 Cube 通知目标块。FIFO 路径在 AIV0 上执行 `TPUSH` 写四槽 Mat FIFO，Cube 执行 `TPOP` 和 `TFREE`。每个路径有独立的编译入口。扇出数为 N 时共享同一个 Vec 源或重排结果，并执行 N 次传输，写入互不重叠的 Mat 目标块。FIFO 槽位采用含保护区的步长，在所测扇出范围内不回绕。

正确性运行以每个目标块两侧均带不同保护字节的 L1 初始值开始。AIC 回读完整的物理 L1 范围，并从每个 Mat 目标块执行与单位矩阵的精确乘法。主机参考实现独立按逻辑坐标枚举 NZ 元素，校验所有 L1 元素及保护区、每个 FP32 输出、GM 保护区和只读输入。逻辑元素使用互异、可精确表示的二进制数，改变行、列面板或面板内元素顺序都会改变参考输出。负对照故意修改参考值的一个字节，确认启动器在预期位置拒绝该结果。

独立的 BF16 16×16 FIFO 正确性实验向四槽 FIFO 发送六个不同数据包。Cube 在归还槽位信用前记录每个包及其保护区。最后两个包复用前两个槽位，用于发现过早归还或读取旧数据。

## 矩阵及排名

| 阶段 | 行 × 列 | 消费者数量 |
| ---- | ------- | ---------- |
| 训练 | 16×16、64×16、16×64、32×32、32×128、64×64 | 1、4 |
| 留出及确认 | 48×16、64×32、64×128、128×64 | 1、2、4 |

训练和留出均覆盖 FP16、BF16、显式传输和 FIFO。每个实验使用两个相互独立的进程批次，第二批顺序与第一批相反。两批均包含独立进程执行的相同普通 NZ 二进制作为对照。默认每个进程进行两次热身和四次正式采样。周期采用模拟器配对的 `TASK_BEGIN` 和 `TASK_DONE`，并对首尾运行做精确验证。

端到端计时包括 GM 源加载、Vec 重排、交接和 Cube 消费。传输分量使用预先排布的源并保留相同的交接和 Cube 路径。重排分量与匹配的预排布对照比较加载及回写，并报告配对周期差值。这些分量均含运行环境中的开销，不能直接解释为独立流水线延迟。

使用非负最小二乘拟合重排对照周期，使用扇出 1 和 4 的传输差值估计每个目标相对于普通 NZ 的传输代价差。各路径共有的绝对传输代价与 Cube 读取混合，因此不作估计。预测使用一次共享重排加扇出数量乘以每个目标的传输差。留出执行前冻结系数、预测和 SHA-256，使用相同二进制的对照测量确定平局范围，报告两两比较及最优路径的预测一致性。确认阶段使用独立进程、新输入种子和逆序用例。到达时间上限后保留待验证的实验、失败阶段和测量记录。仅在留出与确认均有明确一致结果时建立最优路径结论。

采集器为各阶段保留时间。默认训练、留出和确认分别使用测量窗口的 55%、78% 和 95% 作为累计截止点，剩余窗口用于留出的重排及传输分量。未使用的时间可传递至后续阶段。`plan.json` 和采集记录区分计划实验及已记录实验。

交付带校验和的归档与耗时，包含通过及缺失的门槛、实测组、排名分歧、相同二进制的对照波动、留出一致性和重新确认结果。

归档首先保存 `status.json`、`ledger.jsonl` 和 `plan.json`。`archive_manifest.json` 列出逐文件 SHA-256、缺失证据及重放所需的依赖。采集器在发布前重新读取并验证归档。可使用 `python -B tests/benchmarks/a5_vec_to_mat/sweep.py --verify-archive /path/to/campaign.tar.gz` 验证收到的副本。

## AutoLayout 路径评分

Ascend950 对 FP16/BF16 行主序 Vec 到 Mat 的整块传输使用 950PR 软件 camodel 拟合的相对周期。源值仅有一次读取，且读取与定义位于同一执行域。源与目标形状相同，目标偏移为零。显式 AIV insert 和混合 FIFO 共用此模型。每条路径的评分已包括所需的重排。

| 整块形状 | ND 直接插入 | 普通 NZ 重排并插入 | RowPlusOne NZ 重排并插入 |
| -------- | ----------: | -----------------: | -----------------------: |
| 单面板，16–64 行 | 0 | 18.17 + 1.072 × 行数 | 18.17 + 1.072 × 行数 |
| 32、64 或 128 列 | 不可选 | 0.501 × 行数 × (列数/16 − 1) | 0 |

行数为 16 的倍数，最多 128 行，最多 8,192 个元素。指令合法性和 Vec 容量检查仍然生效。拟合使用 `d1928ba5` 的 950PR 归档中 `scores/training-rankings.json` 的十组单消费者数据，合并两种类型和两种协议。单面板用六组数据拟合普通 NZ 与直接插入的差值，宽面板用四组数据拟合普通 NZ 与填充 NZ 的差值（过原点）。模型给出的最快路径与归档中十六组单消费者留出结果一致。模型形式是在观察排名之后选定的。

对于共享源，有分项标定值时，分别计算重排和各次插入的代价；否则沿用既有后端路径。标定工具用常数项、行数 × ceil(列数/128) 次向量迭代以及行数 × 列数/16 个有效 32 字节块拟合重排，用列数/16 − 1 个跨面板间隔拟合填充布局的插入代价差。单消费者测量无法确定这些分项系数。

### 由向量生产者直接写 NZ

AutoLayout 可考虑让已提取的 BF16 向量函数直接写普通 NZ。编译器要求 Tile 私有、
全部元素有效、向量函数只有一个调用点，随后只有一个 Mat 消费者。每次可识别
的寄存器写入均从 16 列边界开始，且不跨逻辑行。生产者直接写入原 UB 分配。
单独重排需要第二个分配，并在生产者执行后转换。

求解器比较直接生产者的分块跨步写入和普通 NZ 插入代价，与常规路径的连续写入、
重排和插入代价。写入代价按寄存器通道数和以 32 字节为单位的块间步长匹配。
已有相对标定从已写好的行优先数据开始，因此后端需要补充分项测量才能对直接生产者
评分。编译器探针可指定 `register-nz` 检查该路径，无需使用代价估计。
如果常规方案中的重排超出 Vec 容量，求解器可以选择已验证的直接写入方案来满足
容量限制。未知的周期代价不参与路径排序。

进行 camodel 对比时，从同一个 AutoLayout 前的 BF16 寄存器类型转换程序出发。
分别以 `register-nz`、`plain` 和 `row-plus-one` 运行
`auto_layout_solver force-vec-to-mat`，然后对各方案运行正式的后续编译和 PTOAS。
在两个协议中保持输入、类型转换、Mat 目标与 Cube 消费者相同，比较任务完成周期。
使用周期数据前检查完整的 Mat 数据与 Cube 输出。该对比给出完整路径的排名。
拟合写入、重排和插入的分项代价需要单独设计配对对照。

[FP8 向量到 Cube 的交接](a5-fp8-vec-to-cube-layout-design.md)
