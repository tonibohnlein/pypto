# AutoLayout 算子成本

AutoLayout 在生成 PTO 代码前，为程序选择兼容的布局和实现。
它在满足目标后端的存储、操作数及降级约束的前提下，最小化算子和转换的估算周期。
[AutoLayout 策略](../passes/00-pass_manager.md#autolayout-策略)说明了如何启用布局选择、
允许具名只读输入参与选择，以及如何准备派发输入。

## 合法配置与优化目标

提取阶段建立生产者布局和算子配置的候选集合。每个配置包含输入槽、输出布局和估计执行成本。
目标后端的布局能力、实际 tile 几何形状、有效区域和降级实现决定候选配置是否合法。
求解器在此集合中选择配置。写回（writeback）阶段生成选定的实现并检查其能否降级。

目标函数累计每个选定配置按调用次数产生的成本，以及每个实际转换按执行次数产生的成本。
当两种布局描述相同字节时，元数据视图（metadata view）无需支付复制成本。
若具名 ND 输入被选为 NZ，可能需要加载器打包。在有限的 `expected_uses` 次调用内，
可复用输入的打包只计费一次。`steady_state` 评估复用输入已打包后的单次调用。
准备输入和持有其物理存储仍有运行时开销。仅跨一个 C0 的密集输入在 ND 与 NZ
字节顺序相同时也可通过视图分块。

成本模型使用绑定目标的布局、L0 和内存规格。例如 Ascend910 和 Ascend950
使用不同的 NZ 加载编码。估算器先确定合法的传输方式，再使用目标的速率计价。
成本估算用于对合法实现排序。

## 分析式估算

| 工作 | 估算方法 |
| ---- | -------- |
| 常规 Vec 算术 | 元素数除以 Vec 吞吐率。若后端提供对应参数，密集列扩展还按行和寄存器块计入指令发射成本。 |
| Cube MAD | 目标的指令发射开销，加上按数据类型执行次数和目标吞吐率折算的 M、N、K 分形块数。M、N 采用 16 元素块，K 块长度为目标分形字节宽度除以操作数字节宽度。 |
| ND 加载至 Mat | 有效载荷字节数除以连续或跨步带宽。每行每个 C0 块的寻址项目前在两个目标上均为零。跨步短行按行宽与目标访问粒度的差距计入惩罚。 |
| NZ 加载至 Mat | 批次数乘以有效行数、列块数和 32 字节，再除以 NZ 带宽。窗口必须符合目标的寻址编码。模型预留了每次额外突发传输的指令发射成本，目前两个目标均采用零值。 |
| GM 输入打包 | 固定启动开销加上载荷字节数除以打包速率。 |
| Vec 转置 | 固定启动开销，加上按片上重排速率读写整个载荷各一次。配套视图可复用这块存储。 |
| A5 Vec 平坦布局打包至 NZ | 固定启动开销加逐行操作。每行按 256 字节块计入读写，包括带掩码的末块。普通 NZ 另有寻址成本，其正比于 32 字节面板数减去块数后的非负差值。 |
| Vec 到 Mat 传输与后续移动 | 每个读者按相应速率和布局成本计入载荷传输，以及后续从 Mat 到操作数空间的移动。 |

Mat 重复加载超出源数据占用的流量可应用 L2 重读折扣。额外指令发射仍按每次调用计费。
这些估算描述编译器优化的目标。实际耗时还取决于操作重叠、同步、内存行为、派发和准备工作。

## A5 交接与共享存储

显式 AIV 插入、混合 FIFO 传输与受支持的 split FIFO 传输使用同一物理操作数契约。
对于兼容的 FP16 或 BF16 tile，若对齐的平坦源和 Mat 目标都只占一个 32 字节面板，
插入可直接使用原生传输。更宽的平坦输入在后端和有效窗口允许时需打包。
split FIFO 还需证明两个分区的槽兼容，且生产者已写入将被读取的字节。
例如，只写入 128 列槽中的 64 列无法满足该条件。

交接配置标识实际源操作数及所需输入布局。配置可进一步约束转换之前的生产者布局。
读者处的私有适配器（private adapter）改变执行所用的布局。
例如，读者可先使用共享转置得到平坦 tile，再为传输打包到私有分配中。

| 实现 | 成本和存储归属 |
| ---- | -------------- |
| 源码声明的 NZ 操作数或受支持的平坦插入 | 读者支付传输成本。源已满足操作数契约。 |
| 共享 NZ 打包 | 每个数据值与面板步长分配一个副本，副本须支配全部兼容读者，且不能跨越写入或执行边界。各读者分别支付传输成本。 |
| 私有 NZ 打包 | 在每次需要该副本的读取处承担打包和临时存储成本。单独提取的 VF 仍需支付原始源的写入成本。 |
| VF 直接写入 | 对应的联合配置计入 VF 按选定 NZ 面板步长写入的成本与读者传输成本。 |
| 原生生产者直接写入 | 每次生产只计入一份实现成本。编译器取所有读者支持的面板步长的交集，并分别计入读者传输。 |

完全初始化的源即使没有直接寄存器写入方案，也可参与普通打包。直接写入还要求有受支持的
生产者实现和兼容的使用方式，并通过所有权与存活期检查。若 AIV 函数中存在源码声明的静态流水线标志，
需要在通知 MTE3 前手动打包源。仅作用于 Cube 的标志允许汇编器继续为 Vec 插入同步。源码显式管理缓冲区令牌时，编译器添加的打包要求使用 EVENT 同步，
并关闭各 kernel 的 BUFID 覆盖。采用 BUFID 且手动管理令牌的调用方可以自行准备和同步 NZ 源。
[后端布局修复 Pass](../passes/24-resolve_backend_op_layouts.md)
介绍普通的显式 AIV 路径。

例如，生产者成本为 32 周期，打包为 48 周期，两次传输分别为 32 周期。
共享打包共需 144 周期，两份私有打包共需 192 周期，成本为 50 周期的直接生产者共需 114 周期。
这三种方案均计入两次传输。

### Vec 容量

普通 NZ 存储逻辑载荷。RowPlusOne 在分配的存活期内为每个 32 字节宽的面板多保留
32 字节。64×64 BF16 tile 在普通 NZ 中占 8,192 字节，在 RowPlusOne 中占 8,320 字节。
新增的一行改变地址和容量，载荷传输量保持一致。

UB 存活容量估算包含同时存在的源和目标缓冲区、工作区，以及适用时必需的流水线存储。
共享的 64×144 FP16 原生生产者回归测试中，普通 NZ 的估算峰值为 37,152 字节，
RowPlusOne 为 37,440 字节。把 RowPlusOne 的容量限制调至 37,439 字节会触发布局容量修复。
把普通 NZ 的限制调至 37,151 字节后，已有分配将超出容量。布局转换容量检查负责布局引入的
额外存储，常规内存规划器仍需验证原有分配的总占用。

## A5 MX 右操作数转置

Ascend950 的视图路径用于未拆分、完整且密集的 N×K 行主序 `FP8E4M3FN` Vec tile，
并要求源码中存在对应的 `INT8` 位视图链。提取阶段沿位视图、工作区分配、物理转置、
反向位视图和 Right 移动，匹配到 `tile.matmul_mx`。中间值与 Right 结果都必须只使用一次。
若路径中存在对源或其别名的写入、有效区域变更，或编译器无法跨越的未知副作用，
则保留物理转置路径。

后端检查完整的 16×32 FP8 NZ 分形块和兼容的转置 ZN 视图。N 必须能被 32 整除，
K 必须能被 64 整除。Right 加载指令的步长字段必须能表示 N/16 和 K/32。
配对的 `FP8E8M0` RightScale tile 必须具有完整的 (K/32)×N 有效区域和预期的 MX 缩放布局。

| 路径 | 执行方式 | 128×128 载荷的估算额外 UB 峰值 |
| ---- | -------- | -----------------------------: |
| `vec-transpose` | 在 Vec 执行转置，将 K×N 数据打包为 NZ，传输后加载至 Right。 | 32 KiB |
| `mat-view` | 将 N×K 数据打包为 NZ，传输后将 Mat 分配解释为转置的 ZN 视图，再加载至 Right。 | 16 KiB |

示例的容量不含公共源。两条路径均计入打包、传输和 Right 加载成本。
物理路径还需计入 Vec 转置及同时存活的工作区。视图路径保留逻辑 Right 操作数和缩放索引。
`FP8E5M2` 仍走物理转置。此选择仅适用于右操作数载荷，推断出的 MX 左操作数载荷
与打包 FP4 操作数沿用原有表示。

## 探查与验证

在启用了测试的现有 CMake 构建目录中构建原生探查工具（probe）。
它读取在 [InferTileMemorySpace](../passes/22-infer_tile_memory_space.md)
之后、AutoLayout 之前保存的序列化 `Program`。使用生成该输入时的后端。
A5 交接子命令均使用 Ascend950。

对于支持无参数特化的 JIT 入口，可使用导出工具保存 Pass 的实际输入。
以下命令以 Ascend950 为例。

```bash
cmake --build build --target auto_layout_solver
python tests/benchmarks/export_auto_layout_input.py model.py entry before.msgpack --backend a5
probe=build/tests/ut/cpp/auto_layout_solver
"$probe" before.msgpack --backend a5 --dump-costs
"$probe" before.msgpack --backend a5 --dump-parity > parity.tsv
"$probe" before.msgpack --backend a5 --dump-parity --solver-mode dp --time-parity
"$probe" list-vec-to-mat before.msgpack
"$probe" explain-vec-to-mat before.msgpack --write-priced-ir after.msgpack
"$probe" explain-vec-pipe before.msgpack --vec-capacity-bytes 37439
```

`--dump-parity` 报告候选布局、估算成本、选定配置、转换和 Vec 峰值，也支持
`--vec-capacity-bytes`。`--time-parity` 测量主机求解时间。比较不同版本时，
分别保存输出，并使用相同的输入、后端、求解模式和容量。检查候选集合、选择及目标函数总值，
并独立检查候选的合法性。写回后继续运行剩余的 Pass，以生成最终程序产物。

可使用 `list-vec-to-mat` 输出的位置 ID 强制选择可用路径，例如在满足条件的 MX Right
交接中选择 `mat-view`。对于分项计价的原生 FIFO，定价探查命令支持覆盖
`pack:plain` 等单项成本。生产者和打包成本覆盖在同一源的所有读者间保持一致。
若按协议强制路径，可使用 `force-vec-to-mat INPUT OUTPUT PROTOCOL ROUTE`，
协议可取 `aiv-insert` 或 `mixed-fifo`。强制路径和修改价格仅影响当前探查调用。

```bash
"$probe" force-vec-to-mat-sites before.msgpack forced.msgpack "${mx_site}=mat-view"
"$probe" price-vec-to-mat-sites before.msgpack priced.msgpack "${fifo_site}=pack:plain=48"
```

移植版本复现了固定研究版本中 232 份捕获布局图的候选成本与求解决策。
补充的 split FIFO 检查涵盖了只初始化 128 列中的 64 列而被拒绝的情况。

原生 CTest 目标 `pypto_auto_layout_solver_test`、`pypto_auto_layout_pass_test` 和
`pypto_auto_layout_a5_test` 覆盖求解、提取与写回，以及 A5 规则。
验证发射路径时，应比较同一特化下生成的 PTO 以及汇编后的调用方与辅助函数。
在硬件上应使用独立的数值参考检查数据和缩放值。对照实验应匹配构建与输入，
区分准备开销和稳态测量，并在同一设备上比较耗时。原始实验条件、用例和测量历程记录在
[固定版本的 A5 校准记录](https://github.com/tonibohnlein/pypto/blob/2851f7051ee3d98c858868f36da28ed057977891/docs/zh/dev/codegen/a5-vec-to-mat-calibration.md)中。
