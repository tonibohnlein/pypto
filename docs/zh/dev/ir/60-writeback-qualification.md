# 阶段 4 写回验证

下表记录主机编译结果。每行分别给出 Tile 路径、PTOAS v0.80 汇编和 Buffer 同步所有权的证据。结论适用于表中测试的形状、目标和模式。设备正确性与运行时间仍需实测。

| 目标和写回变体 | Tile 和汇编证据 | Buffer 路径 |
|---|---|---|
| A2/A3，Acc → GM，FP32 → FP32，ND | 整块与 96×528 分块均保留源形状和目的字节覆盖，末块宽 16。开关 AutoSync 得到相同的分块，启用时可汇编。 | 选用 Buffer；启用保守前缀策略时由 PyPTO 管理同步。 |
| A2/A3，Acc → GM，FP32 → FP32，NZ C0=8 | 32×64 与 96×528 均可汇编。后者分为 256、256、16 列，独立检查确认每个输出元素恰好覆盖一次。 | 两例均由 PyPTO 接管。 |
| A2/A3，Acc → GM，INT32 → FP16，NC1HWC0，标量 0.5 | 将 32×32 乘积写入带偏移的 1×2×2×16×16 窗口，汇编通过。 | PyPTO 接管；回放验证乘积与空间间隙中的原值。 |
| A2/A3，Acc → GM，NC1HWC0，普通写回 | FP32 → FP32/FP16/BF16 和 INT32 → INT32 四例均可汇编。 | 四例均由 PyPTO 接管。 |
| A2/A3，普通 NZ C0=16 写回 | DSL 生成五维分块描述符；A2 上 FP32 → FP32 和 INT32 → INT32 两例均被 `make_tensor_view` 拒绝，要求末维为 8。 | 尚未通过汇编验证。 |
| A2/A3、A5，Acc → GM，INT32 → FP16，ND，常量、运行时 FP32 或打包 64 位缩放 | 测试检查 FIXPIPE 标量打包与操作数。各目标及控制形式仍须逐项验证汇编。 | 当前由 Tile 处理，Buffer 缺少带缩放传输规则。 |
| A2/A3、A5，Acc → GM，INT32 → FP16，ND，逐列 Scaling | Tile 保留 `fp` 操作数及阶段属性。A5 默认阶段可汇编；最终阶段的 `fp` 写回要求使用默认 `stPhase`。 | 由 Tile 处理。Buffer 需描述 Scaling 的局部读取。 |
| A2/A3，Acc → GM，FP32 → FP32，ND 原子加 | 目标支持此类型组合；操作读取并写入目的字节。其他类型和目标仍需逐项验证。 | 已有 FIX 管线原子写回契约。 |
| A2/A3、A5，批次 Acc → GM，INT32 → FP16，ND 缩放 | 展平测试验证每页均保留缩放操作数。 | 带缩放的批次写回仍缺 Buffer 规则。 |
| A2/A3、A5，Acc → Mat，INT32 → FP16，标量或 Scaling | Tile 测试覆盖移动、插入和提取；A5 默认阶段可汇编带 Scaling 的 TMOV、TINSERT、TEXTRACT。 | 带缩放 Mat 写回仍需 Buffer 规则。A2/A3 无缩放的 FP32 → BF16 ReLU 插入有独立几何契约。 |
| A5，Acc → Vec，INT32 → FP16，标量或 Scaling，ND 邮箱 | 直接传输测试覆盖整块、源窗口、目的窗口、运行时和打包控制；包括指定通道的已测形式均可汇编。 | 端点直接传输有独立准入条件，其 Buffer 所有权仍待验证。 |

A2/A3 共九个用例同时通过汇编和所有权验证。三个对照重现了汇编限制，包括两个 A2 NZ C0=16 用例和一个 A5 非默认 FBUF 阶段。ND 缩放、逐列 Scaling、批次缩放、带缩放 Mat 写回和 A5 Acc → Vec 这五行仍需 Buffer 验证。量化变体见[量化矩阵](60-gate4-quant-qualification.md)。

FIXPIPE 按物理行距读取有效 Acc 窗口并写入目的窗口。原子加还读取目的原值；部分写回须保留窗口外的字节。默认阶段的空写回可以消除，最终阶段的空写回仍有同步语义；PTOAS 拒绝了测试中的静态空最终写回。现有 `buffer.store` 契约把 Acc 写回分派至 FIX 并记录操作数效果。未来变体的隐式工作区和资源预留需依据各自的原生契约。[类型支持](../../../../src/backend/ascend/ascend_fixpipe_spec.cpp) · [GM 类型组合](../../../../src/backend/ascend/pto_ops_memory.cpp) · [准入](../../../../src/ir/transforms/select_buffer_ir_functions_pass.cpp) · [操作效果](../../../../src/backend/common/buffer_sync_contract.cpp)

首轮主机测试通过 225 例。独立的 A5 向量函数对象编译缺少 CANN 环境和 `bisheng`。随后 37 个写回、原子、批次和分块用例通过；当时的调试代码生成测试通过 200 例，含两个分块回放用例。三个汇编拒绝的本地复现记录位于 `build/plan60-gates234/matrix/`。[直接写回](../../../../tests/ut/codegen/test_direct_fixpipe_writeback.py) · [PTO 操作](../../../../tests/ut/codegen/test_pto_codegen_ops.py) · [NZ 分块](../../../../tests/ut/ir/transforms/test_block_nz_tensor_views.py) · [批次展平](../../../../tests/ut/ir/transforms/test_flatten_tile_nd_to_2d.py)
