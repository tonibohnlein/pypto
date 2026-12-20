# AutoLayout

`AutoLayout` 紧跟在 [InferTileMemorySpace](22-infer_tile_memory_space.md) 之后，
在 [LowerOrderedColumnBroadcasts](22-infer_tile_memory_space.md#lowerorderedcolumnbroadcasts)
之前运行。在 `ir.compile` 或 `PassManager.get_strategy` 中选择
`ir.OptimizationStrategy.AutoLayout` 即可启用。`Default` 策略省略此 Pass。

该 Pass 分析 Tile 生产者及其按原操作数次序排列的用途。后端给出合法的实现和布局转换、
预估周期数及其物理存储需求。求解器可以选择直接写入新布局的生产者，也可以让多个
读取者共享一次布局转换。例如，向量函数可以直接写入 NZ 目标。如果生产者保留原布局，
多个 Vec 到 Cube 的搬运可以共享一个 NZ 副本。

容量检查使用目标设备中受影响内存空间的容量。嵌套的串行语句体与所属函数共享分配域，
已知循环次数用于对工作量加权。每次执行所在语句体时，共享副本在计划指定的位置只生成一次。
控制流条件、循环携带值和 yield 保持原位。FIFO 的现有分配及通信协议仍由混合核降级处理。

对于 A5 NZ 块写入，默认分析模型为普通面板行距计入
`rows × (panels − ceil(panels / 8))` 个额外的未交错面板地址。
该估算适用于直接写入的向量函数和 TMOV 重排。`RowPlusOne` 改变面板行距，
因此其地址估算为零，但每个面板增加的 32 字节行仍占用 Vec 容量。
单面板写入的两种行距的地址估算均为零。不切分的 FIFO 按有效载荷中的块及突发传输计价，
跳过的源间隙块默认不计价。估算用于比较实现的优先级，不预测硬件延迟。

如果单个物理分形的字节顺序与 Mat 接收缓冲区相同，后端也可以提供不切分的平坦 Vec push。
选中的 move 带有降级标记。混合核展开在省略 Vec 重排前重新检查当前已填充的数据和实际传输。

重写要求操作数绑定合法、受影响的存储开销已知、方案可行，并且替换后的 IR 通过验证。
遇到任一检查失败或后端没有适用方案时，Pass 保留原程序。Tile 与 Buffer IR 的选择
仍遵循当前内存规划器配置和后端支持情况。
