# 后端扩展与降级

> 跟踪 issue [#948](https://github.com/hw-native-sys/pypto/issues/948)

## 后端分层

公共层的 `Backend` 持有已注册的算子规则，并通过 `GetArchFamily()` 标识架构族。
`Backend910` 和 `Backend950` 均返回 `"ascend"`，序列化类型名分别保留为
`"910"` 和 `"950"`。各架构可在后端构造期间注册不可变的类型化扩展。
扩展的生命周期必须长于后端。`GetExtension<T>()` 返回指针或 `nullptr`，
`RequireExtension<T>()` 返回引用，缺少扩展时抛出 `ValueError` 并列出
目标、架构族和缺少的类型。

Ascend 层在 `backend/ascend/` 中定义 `AscendTargetSpec`，每种目标共享一份
不可变规格。通过 `PassContext::GetBackend()` 可查询算子规则和扩展。
未配置目标时，`PassContext::TryGetBackend()` 返回 `nullptr`。

Ascend 的具体后端位于 `backend/ascend/910/` 与 `backend/ascend/950/`。
每个后端向 `BackendRegistry` 注册单例访问函数、序列化类型名及枚举名。
后端按枚举值顺序列出，顺序与注册先后无关。

## 如何放置后端契约

1. 将单个算子的规则与算子一起注册在 `BackendOpInfo` 中。
2. 为可选特性或特定子系统定义独立的只读扩展。仅在实现该特性的目标上注册可选扩展。
3. 在 `PopulateLoweringPasses` 中控制整个 lowering pass 是否启用。
4. 在 `AscendTargetSpec` 中维护工具链、内核 ABI、内存几何和目标级参数限制。
   能力描述符从已有扩展和算子注册项派生，仅在两者均未表达某项事实时添加目标规格字段。

可通过 `BackendOpRegistryEntry::set_lowering_spec` 为常规算子绑定附加一份由该绑定持有的
目标专用元数据。`BackendOpInfo::GetLoweringSpec<T>()` 返回借用指针，其有效期与绑定一致。
元数据缺失或类型不匹配时返回 `nullptr`。覆盖算子时，应随新的代码生成函数一起提供相应证明。

## Ascend 扩展

两个目标均注册以下契约，其 Ascend 实现在 `backend/ascend/` 下。

- `AscendTargetSpec::toolchain` 描述 PTOAS 调用、仿真器、启动 API、三级算子的显式临时空间和精度选择。
  `CheckAscendIncoreDataTypeSupport` 通过 `supports_packed_fp4_incore` 检查打包 FP4 的载体 ABI。
  仅 950 支持两种打包 FP4 格式。
  `kernel_abi` 管理包装器与 lane 下发的契约，包括运行时 subblock 桥接和无切分时的双 AIV 下发。
  `memory` 提供 GM 访问粒度、L2 缓存行大小与最内维性能提示阈值。
- `AscendCastSpec::edges` 列出类型转换合法化所用的有向单指令 TCVT 转换。
- `AscendL0Spec` 提供 Cube 分块约束、累加器对齐、Mat 临时缓冲区精度和经过标定的
  `AscendL0CostModel`。分块选择与物理空间分配使用同一条 L0C 对齐规则。
  `SupportsMatToBiasMove` 检查源类型与偏置类型。`acc_to_nz_gm_store_max_cols`
  表示 Acc 写入 NZ 格式 GM 的最大列数，910 和 950 均为 4095。
  `AscendFixpipeSpec` 描述写回转换模式，包括 950 上带系数的 FP32 到 FP32 TSTORE
  （不适用于 TMOV、TINSERT 或 TEXTRACT）。
- `AscendCrossCoreSpec` 描述传输环和本地环、传输布局、Fixpipe 尾处理及同步规避措施。
  传输视图与消费者环槽位规划函数显式接收该规格。
- `sync::ResourceCatalog` 提供事件、信号及缓冲区信用池。`sync::FindResourceCatalog(target)`
  按目标名称查询 `GetBuiltInBackends()` 中的目录，查询独立于当前配置的后端。

读取可选特性前应检查 `GetExtension<T>()`，空指针表示目标不支持该特性。

- **910** 注册 `AscendBufferIrSpec` 以支持 Buffer IR 选择、转换及索引操作，并注册
  `AscendLocalSoftwarePipelineSpec` 以支持运行时确定迭代次数的本地软件流水线。
- **950** 注册 `AscendSimtSpec`（线程块维度、线程数上限及寄存器分档）、
  `AscendRegSpec`（RegScope、VF 和合法寄存器类型）、`AscendUrmaSpec`（描述符临时空间）、
  `AscendMxSpec`（缩放因子寻址）和 `AscendFlatGatherSpec`（使用扁平索引对整个二维 tile 做 gather）。
  缺少 gather 扩展时，降级过程逐行处理。

架构无关的 `HardwareLoopCapability` 位于 `backend/common/`。注册后，
`PassContext::GetHardwareLoopProfile()` 返回该扩展的配置。两个内置目标对通用循环均使用默认的不支持配置。
Ascend950 还通过 `AscendRegSpec` 提供 `ir.hardware_loop` 能力，在 `pl.reg_scope()` 内由 VPTO VF 下降实现 `pl.hardware_loop`。Ascend910 没有这两种扩展。

## Ascend 内核 ABI

`AscendTargetSpec` 保存 PTOAS 目标与参数、仿真平台、启动 API 以及目标专用的
内核 ABI 配置。

`AnalyzeAscendKernelAbi(func, backend)` 遍历一次函数体，返回隐藏参数及包装器
调整信息。PTO 代码生成与 Python 包装器使用同一份分析结果，确保在用户派生参数后
追加相同的参数。追加顺序为原始下发参数、SDMA 工作区、L2 别名偏移、SPMD block
和 subblock 标识。在 `Backend910` 上，绕过 L2 的加载使用运行时提供的 L2 别名偏移，
符合条件的切分 AIV FIFO 调用使用运行时 lane。在 `Backend950` 上，对于在两个 AIV
lane 下发且读取运行时 lane 的内核，包装器移除 PTOAS 生成的单 lane 入口保护。

## 构建降级流水线

`PassManager` 创建 17 个前端与张量 pass，随后调用
`Backend::PopulateLoweringPasses(pipeline, options)`。两种 Ascend 后端共用同一套降级顺序。
开启 Buffer IR 时，每种规划器都会在地址分配前校验存储。PTOAS 跳过地址分配及分配后校验。
DSA_RP 和 PTOAS 均跳过旧的内存复用 pass。后端基类默认追加零个 pass。

可用 `PassManager.get_strategy(backend=target)` 显式指定后端。
否则，管理器从活动上下文或全局配置中选择后端。尚未选择目标时，独立构建流水线使用 910 的顺序，并保持全局后端未配置。

## 前端支持契约

每个后端通过 `GetCapabilities()` 发布开放的 `BackendCapability` 描述符。`ir.*` ID 由 IR 方言定义，各架构族拥有自己的命名空间。`HasCapability(id)` 对未知 ID 返回 false。Python 通过 `get_built_in_backends()` 枚举后端并读取同一组描述符。

名称与调用查询先检查代码生成注册项，再查前端支持规则，最后调用架构族的 `CheckLoweredOpSupport`。复合算子在下降前需注册规则。仅按名称查询时，传入的调用为空。使用 `CheckTypeSupport`、`CheckStmtSupport`、`CheckFunctionSupport` 检查类型、作用域和函数签名。`Unsupported` 携带诊断原因；证据依赖后续下降时返回 `Unknown`。

## 注册算子规则

`Backend::CheckOpSupport(op_name)` 检查指定后端是否支持该算子。
`Backend::CheckOpSupport(call)` 还会执行已注册的操作数规则。
`src/backend/ascend/pto_ops_*.cpp` 中的共享实现会在各后端注册算子时绑定 `AscendPtoTarget`。
例如，两个目标都注册了 `tile.cmps`，其中仅 A5 支持 INT32 的大小比较。

```python
from pypto import backend

target = backend.get_backend_instance(backend.BackendType.Ascend910)
result = target.check_op_support("tile.matmul_mx")
assert result.status == backend.OpSupportStatus.Unsupported
assert not result.supported
# target.check_op_support(call) checks an existing ir.Call and returns the same result type.
```

`OpSupportResult.reason` 说明拒绝原因或缺失的信息（`Unknown`），支持时为空字符串。
C++ 分配器通过 `Backend::GetOpAliasRule(call)` 查询必须与输出分开存储的输入下标。
缺少规则或下标列表时使用 IR 算子的默认规则。显式空列表表示没有额外限制。
A5 上的 PReLU 禁止输入 0 和 1 与输出共用存储。Cast 在两个目标上做拓宽转换时均禁止输入 0
与输出共用存储，A2/A3 上的窄化转换也有此限制。

`tile.sel` 和 `tile.sels` 在 `BackendOpInfo::scratch_plan_func` 中注册临时空间
规划函数。TSELS 还在 `validate_func` 中注册既有的 dtype 和 MemRef 别名检查。
`PTOCodegen` 在生成 Tile PTO 前调用验证函数。两个后端共享
`pto_ops_select.cpp`，各自的目标规则在注册时绑定。原有的四个 select 专用虚方法
`GetTselScratchSpec`、`GetTselsScratchSpec`、`SupportsTselDataType` 和
`SupportsTselsDataType` 已移除。

Pass 使用 `PassContext::GetBackend()` 查询算子规则。该接口保留现有的全局目标
解析方式，无需由各上下文持有目标。未配置目标的独立 select 降低保留原有的 A5
临时空间规格和 dtype 处理行为。

```python
from pypto import DataType, backend

target = backend.get_backend_instance(backend.BackendType.Ascend910)
plan = target.plan_op_scratch("tile.sels", DataType.FP16, source_cols=128)
# Required: FP16 [1, 128], one physical source row.
```

`Required` 携带以元素为单位、只读的 `TileScratchSpec`。`NotRequired` 表示无需
临时空间。`Unknown` 表示缺少必要输入，`Unsupported` 表示候选方案不受支持。
已注册但没有规划函数的算子返回 `None`，查询未注册的算子时抛出错误。
查询无需读取全局目标、创建 IR 或分配内存。

调用方提供的临时空间原样传递，包括 A5 上其他 dtype 的占位空间。迁移保留既有的
编译器检查和 PTOAS 校验，生命周期与复用继续由内存分配及现有的 IR
workspace 和 alias 元数据决定。

### Cast 临时空间规则

`tile.cast` 在 `pto_ops_cast.cpp` 中随代码生成一起通过 `f_plan_scratch`
注册临时空间规划函数。目标在注册时绑定。`InitMemRef` 和代码生成均调用
`Backend::PlanOpScratch("tile.cast", request)` 查询该规则。

Cast 查询接收 `source_tile` 中不可变的物理与有效形状、`target_dtype` 和实际的
`saturating` 模式。若另外提供 `source_dtype`，它必须与 tile 一致。缺少输入或
容量计算依赖的形状为动态值时返回 `Unknown`。维数不合法时返回 `Unsupported`。
调用方在原始算子位置给出诊断。A5、原生转换及饱和转换无需静态形状便可返回
`NotRequired`。

```python
from pypto import ir

source = ir.TileType([4, 128], DataType.FP32, tile_view=ir.TileView(valid_shape=[3, 96]))
plan = target.plan_op_scratch(
    "tile.cast", source_tile=source, target_dtype=DataType.INT16, saturating=False
)
# Required: INT8 [1, 1152], including the physical row pitch for partial validity.
```

PyPTO 和 DSA-RP 在 `InitMemRef` 中根据返回的规格生成显式临时空间。PTOAS 继续
分配隐式临时空间。代码生成会为依赖临时空间的转换提供静态有效范围视图。
调用方显式传入的临时空间保持原样，并沿用既有检查。

## 可选的 Tile 布局描述

`LayoutImplementation` 是定义在
`include/pypto/backend/common/layout_implementation.h` 中的可选 C++ 扩展。
内部调用方可以显式传入后端构建布局实例，也可以使用当前 `PassContext` 中的目标。
默认降级流水线不执行布局选择，也不应用选定的方案。未配置目标或缺少扩展时，
构建器保留输入 IR，且不提供可用于选择的基准方案。

- `DescribeOperation` 接收带类型的调用、赋值结果（若有），以及可获得的逻辑访问、
  操作数和执行信息。它返回普通降级的依据，也可以提供备选布局及其执行方案。
  固定生产者直接返回输出绑定和工作区证明。仅在已证明写入有效时设置
  `defines_valid_result`。发布结果时还要检查存储版本和初始化情况。加载虽然没有
  Tile 数据端口，仍需证明 GM 窗口覆盖范围。归约的显式临时操作数已计入其存活分配。
  收缩操作必须区分新写入的 Acc 和复用已有累加器的情况。
- `DescribeConversion` 接收值的 Tile 信息、源布局、目标布局和放置信息。
  返回空值表示不允许该转换。合法且可执行的转换可以省略估算。常规降级在需要时仍可
  绑定该转换。AutoLayout 在物理计划中保留这项固定工作及其存储，其成本不参与比较。
- `DescribeFixedInput` 为经过验证的有副作用读取方描述输入布局。使用该输入时，读取方的
  工作量及临时空间保持不变。转换方案可以提供带类型的展开，显式声明新分配和临时空间，并将
  新分配的别名作为可见结果。常规解析和 AutoLayout 绑定同一个展开。A5 DN 写回使用物理
  转置及其逆向元数据视图。
- `ValidateRetainedConfiguration` 验证加到原调用带类型模板中的目标属性。绑定保留原有
  SSA 操作数、结果描述符及其他调用字段。重新验证使用改写后程序中的信息。如果读取填充
  需要初始化逻辑元素以外的数据，请检查当前生产者。
- `DescribeExternalStorage` 接收一个分配域的完整位置清单和待查询的内存空间。返回预留
  字节数或未知状态、覆盖的精确 SSA 底层存储，以及未证明的存储是否也限于该域。预留大小或
  单个底层存储的覆盖范围未知时，只有证明存储局限于该域且该域独立，才可仅在该域退回
  常规方案。应考虑使用此预留空间的固定位置。Ascend 负责其通道容量和协议。
- `ValidateExternalResult` 检查现有外部底层存储上的候选描述符。单独的
  `changed_external_result` 证明标明底层存储、域、内存空间、预留范围、覆盖范围、可读
  字节数、协议和释放位置。后端在每个快照中验证访问和释放语义。保留原声明描述符和外部
  存储契约时使用 `preserved_external_result`。借用数据证明可以授权建模的原生读取使用原底层
  存储直到精确的释放位置。它不能授权替换为配置化的读取者。

在后端构造函数中通过 `RegisterExtension` 注册不可变的 `LayoutImplementation`。
必须根据该目标的降级规则和分配大小实现 `DescribeOperation` 和 `DescribeConversion`。
其余钩子可选。构建器验证返回值，并对每个动作的
一次性开销和每次执行的周期开销做一次加权。求解和方案解析使用保存的依据。
对于没有备选方案且固定执行的动作，可以显式使用零差分成本。
缺少成本估算的方案无法参与选择，临时空间未知时无法证明容量满足约束。

Ascend 在常规绑定中一起注册简单算子的原生指令族和可选的寄存器指令。
`src/backend/ascend/pto_ops_elementwise.cpp` 中的共享注册函数还安装原生类型检查和代码生成函数。
仅支持矩阵的能力列出受支持的数据类型，并要求操作数形状相同且有效区域覆盖整个矩阵。
广播形状需要单独的原生及寄存器实现契约。经证明的显式配置可以提供常规存储和读取方证明。
如果没有具备同等证明的备选方案，则保留该配置。

借用存储的结果（例如 Ascend 中接收的 Mat FIFO Tile）不会额外占用独立分配。
该内存空间的容量仍需根据底层预留空间的依据来验证。如果只检查 Vec 容量，
即使 Mat 的预留空间尚未确定，检查也可以通过。

## 内存容量

`Backend::GetMemSize(space)` 与 `backend.get_mem_size(space)` 返回所属 SoC 中第一个匹配内存组件的字节容量。
未建模的空间返回零。该值是单个组件的容量，无需乘以核数或 die 数。

## 新增后端

1. 在架构族目录下添加具体后端，并在其翻译单元中注册单例。
2. 注册算子规则和不可变扩展，按需覆写降级接口以追加目标 pass。
3. 使用 `pypto.backend.driver` 中的 `register_compile_driver(arch_family, driver)` 注册编译驱动。
   `generate` 返回产物文件映射，`multi_chip_orch_names` 返回编排入口名集合。Ascend 驱动按需加载。

## Python 访问方式

显式传入后端可以独立于全局配置分析 Ascend 函数。省略后端参数时使用已配置的目标。
选择目标前，`try_get_backend()` 返回 `None`。

```python
from pypto.pypto_core import backend, passes

target = backend.get_backend_instance(backend.BackendType.Ascend950)
target.get_arch_family()  # "ascend"
target.get_type_name()   # "950"
target.get_target_name()  # "a5"
spec = backend.get_ascend_target_spec(target)
assert spec is not None and spec.pto_target_arch == "a5"

ctx = passes.PassContext([])
configured = ctx.try_get_backend()

# func is an ir.Function, for example from a lowered program.
abi = backend.analyze_ascend_kernel_abi(func, backend=target)
abi.uses_subblock_param
abi.needs_runtime_aiv_lane_prologue_strip
```
