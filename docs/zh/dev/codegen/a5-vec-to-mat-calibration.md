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

在 A5 上，未拆分的 Vec 到 Cube FIFO 将 tile 传入 NZ 格式的 Mat 槽位。直接写到 Left 或 Right 的 move 还包含一次从 Mat 到该操作数的传输。AutoLayout 与混合内核展开使用同一槽位布局，两种写法均只对这次传输计费一次。有效范围覆盖整个单面板且底层分配满足行距与对齐要求时，Vec 可直接提供 FIFO 数据；其他读者仍使用原分配。路径排序沿用已测量的形状、生产者和使用次数范围。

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
| 单个 16 列面板 | 0 | 18.17 + 1.072 × 行数 | 18.17 + 1.072 × 行数 |
| 至少两个 16 列面板 | 不可选 | 0.501 × 行数 × (列数/16 − 1) | 0 |

模型适用于行数和列数均为 16 的倍数的整块。原始单面板扫描覆盖 16–64 行；多面板扫描覆盖 32、64、128 列，最多 128 行、8,192 个元素。求解器将超出该范围的代价标记为外推。能否生成各条路径仍取决于指令合法性和 Vec 活跃缓冲区的容量。拟合使用 `d1928ba5` 的 950PR 归档中 `scores/training-rankings.json` 的十组单消费者数据，合并两种类型和两种协议。单面板用六组数据拟合普通 NZ 与直接插入的差值，宽面板用四组数据拟合普通 NZ 与填充 NZ 的差值（过原点）。模型给出的最快路径与归档中十六组单消费者留出结果一致。模型形式是在观察排名之后选定的。

对于未覆盖的共享源，有分项标定值时，分别计算重排和各次插入的代价。标定工具用常数项、行数 × ceil(列数/128) 次向量迭代以及行数 × 列数/16 个有效 32 字节块拟合重排，用列数/16 − 1 个跨面板间隔拟合填充布局的插入代价差。单消费者测量无法确定这些分项系数。

### 950PR 真机重排排名

完整 Vec 加载后，对于同一基本块中独占该源的一个或多个不同 Mat 目标，根据一次内核调用中的实际循环次数比较普通 NZ 和 RowPlusOne。对新计算出的 Vec 块也检查相同的共享条件；缺乏相应定价时，两种布局持平。多个目标共用一次重排，容量检查覆盖到最后一个消费者。外部权重的复用次数不参与该判断。

| 类型与形状 | 传输协议 | 目标数 | 1 / 16 / 64 次时的优先顺序 |
| ---------- | -------- | ------ | -------------------------- |
| BF16 32×64 | FIFO | 1 | 持平 / 填充 / 普通 |
| BF16 32×64 | 显式插入 | 1 | 持平 / 填充 / 填充 |
| BF16 32×64 | 两种协议 | 4 | 填充 / 填充 / 填充 |
| BF16 64×64 | 两种协议 | 1 或 4 | 填充 / 填充 / 填充 |
| FP16 64×64 | FIFO | 1 或 4 | 填充 / 填充 / 填充 |

数据来自 12 月 5 日的两份 950PR 归档（SHA-256 前缀为 `40cb83d2` 和 `704e0ca1`）。分别计算每个配对块中普通和填充路径的中位耗时之差，再取八个块的平均值。误差带为配对差值的 95% t 半宽，加上同一二进制对照的均值绝对值和 95% 半宽。模型采用首轮差值及第 2–16、17–64 轮的平均增量，超过 64 轮时按最后一段外推，同时扩大不确定度。未测形状和扇出优先选取同类型、同协议中形状匹配、其次扇出匹配的数据；各组预测一致且超过噪声带时才确定优先路径。单次单读若无匹配的实测组则沿用单次几何估算。未知循环次数或差异无法确定时，两条合法路径均保留。外推排名未经独立计时验证。

对于满掩码 FP32→BF16 寄存器转换、reshape 和单目标混合 FIFO，950PR 实测覆盖 16、32、48、64 行与 64、128 列的组合，以及 32×192。每个形状均测试了 1、16、64 次执行。冻结模型估计填充重排相对普通重排节省的时间为 `(epochs - 1) * stores * (0.84525 + 0.14425 * panels)` ns，每条存储指令写 64 个元素，每个面板有 16 列。同一二进制的训练噪声带为 `328.845 + (epochs - 1) * 7.768` ns。首次执行持平；扩展实测确认，64×64、64×128 和 32×192 在 16 和 64 次执行时均选填充重排。对于 32×192 连续执行 64 次，模型估计总计节省 15.58 µs，真机实测为 11.94 µs。求解器使用差值的方向进行排序。

当私有目标完全被覆盖且仅由一个 FIFO 消费时，求解器使用冻结的真机模型对四条路径排序。处于最快预测值噪声带内的路径依次优先选择普通重排、填充重排、直接普通写入、直接填充写入。直接写入复用生产者的 UB 分配。普通 NZ 的块步长为行数，RowPlusOne 为行数加一，每个面板多占 32 字节。该比较用于排序，保留各自的容量约束。对于共享重排的多消费者组，求解器先为整组选择同一种重排，再检查 UB 容量；若填充副本放不下，容量修复可将整组切换为普通 NZ。其他合法形状和已知循环次数可使用外推评分。动态次数时，四条已证明合法的寄存器路径按持平处理。FP8 不属于此拟合范围。

### 由向量生产者直接写 NZ

AutoLayout 可考虑让已提取的 BF16 向量函数直接写普通 NZ。编译器要求 Tile 私有、
全部元素有效、向量函数只有一个调用点，随后只有一个 Mat 消费者。每次可识别
的寄存器写入均从 16 列边界开始，且不跨逻辑行。生产者直接写入原 UB 分配。
单独重排需要第二个分配，并在生产者执行后转换。

求解器为每个交接点枚举能提供所需布局的生产者实现。若各项代价已知，就比较分块跨步写入与插入，以及连续写入、重排与插入的代价。写入代价取决于寄存器通道数和以 32 字节块为单位的步长。缺少生产者耗时差值时，直接写入与相同面板间距的原生实现按同价处理。每条路径保留自己的 UB 分配需求。探针可以强制选择路径来验证代码生成并测量差值。

进行 camodel 对比时，从同一个 AutoLayout 前的 BF16 寄存器类型转换程序出发。
分别以 `register-nz`、`plain` 和 `row-plus-one` 运行
`auto_layout_solver force-vec-to-mat`，然后对各方案运行正式的后续编译和 PTOAS。
已证明合法的混合 FIFO 寄存器转换还支持 `register-row-plus-one`。在两个协议中保持输入、类型转换、Mat 目标与 Cube 消费者相同，比较任务完成周期。
使用周期数据前检查完整的 Mat 数据与 Cube 输出。该对比给出完整路径的排名。
拟合写入、重排和插入的分项代价需要单独设计配对对照。

## 直接生成 NZ 的首个生产验收用例

使用 pypto-lib 的 DeepSeek V4 Flash MTP 预填充入口 `prefill_fwd.l3_prefill_fwd`，参考版本为 `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f`。`prefill_sparse_attn.py` 中的混合核 `native_hca_raw_qk_pv` 计算带掩码的 FP32 概率。行求和读取 FP32 tile，PV 读取以 `rint` 舍入的 32×128 BF16 转换结果。

使用 `Ascend950`、两个逻辑 rank、固定外部布局及 `OptimizationStrategy.AutoLayoutIntermediates` 编译该入口并运行 PTOAS。检查 `next_levels/_prefill_request/ptoas/native_hca_raw_qk_pv.pto` 及其生成的 AIV 和 AIC 源码。

```bash
PYTHONPATH="$PYPTO_LIB_ROOT/models/deepseek_v4_flash_mtp:$PYPTO_LIB_ROOT:${PYTHONPATH:-}" python - <<'PYTHON'
from pypto import backend, ir
from pypto._target import ExecutionMode

backend.set_backend_type(backend.BackendType.Ascend950)
from prefill_fwd import l3_prefill_fwd

ir.compile(l3_prefill_fwd.specialize(), output_dir="build/mtp-prefill-a5",
           backend_type=backend.BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD,
           strategy=ir.OptimizationStrategy.AutoLayoutIntermediates,
           distributed_config=ir.DistributedConfig(device_ids=[0, 1]), dump_passes=False)
PYTHON
```

1. 确认行求和与 BF16 转换读取同一个 FP32 输入，保留掩码、舍入模式和 FP32 行求和。
2. 跟踪转换结果，直到 Vec 到 Cube 的 FIFO push，以及向 PV 左操作数供数的 Mat pop。基线先写入平面 BF16 tile，再将其重排到第二个 NZ tile 并推送。仅见带填充的 push 也可能是这条基线路径。
3. 直接生成路径的验收条件为：生产者按所选 NZ 描述符的面板间距写入 FIFO 源缓冲区，且该边上的平面到 NZ 搬移消失。32 行时，普通 NZ 和 RowPlusOne 的面板间距分别为 32 和 33 个 32 字节块。若使用寄存器写入，还须检查抽取的辅助函数。
4. 设备验收在相同输入下，用独立参考实现比较带掩码的行求和与 PV 输出。分别记录生成代码、数值结果和配对核延迟。强制路由仅用于验证可行性。

上述 pypto-lib 版本在未强制路由时生成的 `TROWSUM` 与 `TCVT` 读取同一 FP32 tile。随后 `TMOV` 将结果重排到 RowPlusOne 缓冲区，再执行 `TPUSH`。此序列是该核的独立重排基线。

在 DeepSeek MTP prefill 的 `staged_swa_qk_pv` 中，输入 IR 只有普通的 32×128 FP32 到 BF16 的 RINT `tile.cast`。A5 AutoLayout 为未拆分的 FIFO 交接提供四种实现。前两种执行 TCVT，再重排为普通或 RowPlusOne NZ。后两种生成向量函数，转换 FP32 输入，并按所选 NZ 面板间距直接写入 BF16。行求和仍可读取原 FP32 tile，只有转换结果要求单一读者。向量函数按行循环，对不足一个寄存器的尾段使用带掩码的索引读取。

直接写入要求完整静态窗口、连续的 Vec 输入、独立分配的结果以及受支持的寄存器转换（FP32 转 BF16 或 FP16，RINT，关闭饱和）。对齐与间距受 NZ 交接和分块跨步写指令约束。已有寄存器生产者的设备模型没有计入用向量函数替换 TCVT 的代价。求解器通过连接生产者和交接点的值，检查转换指令的配置是否与直接写入兼容。在转换之后另加一次布局转换无法满足此要求。比较四条路径时，应使用相同的生产输入并核对 BF16 舍入、填充和后续 PV 输出。

完整窗口的 `tile.col_expand_mul` 也可直接生成 FIFO 数据。矩阵和用于广播的单行输入必须为连续、只读且类型相同的 FP16 或 BF16 tile，乘积只供该交接使用。向量函数在各行之间复用缩放向量，将乘积直接写为普通 NZ 或 RowPlusOne NZ。输入允许有其他读者，分配器会将矩阵保留至最后一次使用，包括 Qwen GDN `wy_fast` 中使用另一缩放行的第二次乘法。常规求解同时考虑两种直接写入和原生乘法加重排。按代价区分相同面板间距的两种实现，需要估算用寄存器向量函数替换原生乘法的代价。

当输入只有一个 16 列的面板时，既可使用扁平布局直接传入 FIFO，也可由生产者直接写入两种 NZ 布局。可用性由目标平台的传输约束和 32 字节寄存器块存储的寻址方式决定。拟合耗时模型时使用的尺寸不会为生产者改写设置尺寸上限。

[FP8 向量到 Cube 的交接](a5-fp8-vec-to-cube-layout-design.md)

### 手写的按行拆分 FIFO

当两端的管道初始化、对端缓冲区以及所有对应的 AIC pop 操作确定同一个 NZ Mat 槽时，AutoLayout 可以为手写的 AIV push 提供布局选项。两个 Vec 核各写一半行。编译器验证私有缓冲区、寄存器存储的行和列覆盖范围、两个目标窗口和分配的生命周期。完整写入时，生产者可以直接写入普通 NZ 或 RowPlusOne NZ，也可以保留独立重排。常规求解包含这四条路径。单独重排需要读写每个 Vec 核的数据；修改已有寄存器存储可以省去这次拷贝。重复交接的设备实测可以区分两种面板间距，但纳秒差值不足以确定生产内核单次交接的绝对周期数。

编译器创建管道之前，完整窗口的 UP_DOWN `tile.aic_gather` 也可以表示同样的双核传输。单独重排时其他读者仍可使用原始 tile。若转换结果只有该交接一个读者且配置兼容，生产者也可将所选布局直接写入本核的缓冲区。两种方案均保留两个核的行窗口以及拼接后的 Mat 槽。对于从元组中取出的源 tile，AutoLayout 会先检查底层存储，再决定是否提供重排。若底层存储是切片或跨步视图，则保留原有传输。

DeepSeek V4.1 drafter 的两个 Vec 核分别写入 32×512 BF16，组成用于 QK 和 PV 的 64×512 KV 块。直接写入可省去两处非空 KV 发布前的重排；空块和概率张量仍沿用各自的路径。
