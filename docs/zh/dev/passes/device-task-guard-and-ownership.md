# 910B2 设备任务 — Qwen 所有权与循环同步条件编码，第 6 阶段

在一张 910B2 卡上执行以下配对实验。设备端只需收到本 Markdown 文件即可开始。AutoSync 分支包含经主机验证的运行时源码、验证记录和重放工具。

## 获取已验证的源码

将 `PYPTO` 设为现有 PyPTO Git 仓库路径，将 `RUN` 设为新运行目录的绝对路径。使用未修改的 pypto-lib 版本 `182990263ee87ef29c835ead20a716e3f4aa3d19`，构建或安装 PyPTO 版本 `95bc2fcf2e246443158d6e6c075fac57a5585789`，并使用兼容的 A2/A3 TensorMap 运行时。归档哈希固定本次设备实验的输入。

```bash
set -eu
mkdir "$RUN"
cd "$RUN"
git -C "$PYPTO" fetch --no-tags https://github.com/tonibohnlein/pypto.git refs/heads/codex/pypto-autosync-clean
git -C "$PYPTO" cat-file blob a90e12cabe011ecb6e59b296d81196e51e15eadd > order6-sources.tar.xz
echo '46fb35b821525f5bad691088f1c0a657ede6075b014a476aef6d70704bce226d  order6-sources.tar.xz' | sha256sum -c -
tar -xJf order6-sources.tar.xz
sha256sum -c SHA256SUMS
```

导出 `LIBRARY`（固定的模型仓库路径）、`CARD`（卡号）、`RESULTS`（输出目录的绝对路径）及 `PYPTO_REBUILD_FROM_PTO=0`。在设备机上编译所附源码。记录运行时、驱动和 CANN 版本、编译耗时，以及实际加载的每个编排和内核目标文件的可执行代码大小与哈希。为每种形状和每个实验组使用独立的运行与缓存目录。同对象对照组复用 current 的实际目录和目标文件。各形状的目录见 `evidence/geometry-sources.json`。

| 实验 | 比较组 | 观测项 |
|---|---|---|
| Prefill 所有权 | `current` 与 `before` | 两组使用相同编译器和入口检查。before 仅关闭私有表依赖处理。Prefill 的编排及两个部分注意力端点发生变化。批量 17 的 decode 两组源码一致。 |
| Prefill 条件编码 | `projection`、`rms` 分别与 `current` 比较 | 每组只替换 out_proj_aiv 或 rms_recip。 |
| Prefill 循环事件 | `q_proj_prime` 与 `q_proj_rolled` | 比较同一滚动循环调度的两种事件协议。 |
| Decode | 40 层的 `prime_q_seed`、`prime_residual`、`phase` 分别与 `current` 比较 | 每组改变一个内核。两层使用 `prime_q_seed` 和 `prime_mlp_out_seed`。 |
| 基准 | Qwen 的 `current` 与 `stock`，以及 `persistent/pypto` 与 `persistent/stock` | 整体入口和独立的持久化 GEMM。 |

各目录内的 `manifest.json` 记录发生变化的文件。若设备编译消除了差异，注明两组原生代码等价。before 是重新构建的受控消融组，补丁和扩展哈希在 `evidence` 中。引用历史结果时单独核对。主机重放中，projection 的同步条件求值次数从 4,800 降至 4,080，RMS 两组均为 1,386。40 次投影调用中，q_proj 的 rolled 和 prime 分别为 31,520 和 28,320，生产版本为 400。单独报告 rolled 与 prime 的差异，并记录 flag 命令、代码大小和延迟。

## 先检查结果和任务分发

测试批量为 1 的 first128、first256 prefill 和批量为 17 的 decode，分别测试 2 层与 40 层。使用种子 4107、4111，各重复三次。输出须全为有限值，每个元素误差不超过 `atol + rtol * abs(reference)`，每行最高分 token 一致。Prefill 的两项容差均为 0.005，decode 均为 0.05。对所有组（含 stock）报告失败并保留失败输出。核对相同形状和种子的输入摘要。每个运行目录使用单个串行提交流。

```bash
python tools/qwen_harness.py --arm B --label current --entry prefill --case first256 \
  --layers 40 --seed 4107 --repeats 3 --capture --device "$CARD" \
  --runtime-dir "$PWD/prefill/current" --out "$RESULTS/first256-current-check"

python tools/decode_replay.py --arm B --label current --entry decode --case b17 \
  --layers 2 --seed 4107 --repeats 3 --capture --rtol 0.05 --atol 0.05 \
  --device "$CARD" --runtime-dir "$PWD/decode2/current" --out "$RESULTS/decode2-current-check"

python tools/run_leaf.py persistent current --root "$PWD" --device "$CARD" --launches 1 --capture
```

Stock Qwen 传 `--arm R`，同对象对照传 `--arm Bp`，其他 Qwen 组传 `--arm B`。确认 first128 跳过部分注意力。在 first256 捕获该路径，统计同一代私有表的分块访问次数，至少两次才可验证跨访问复用。报告轨迹可见的写完成到读任务领取，以及读完成到下次覆盖的依赖；标明未能观测的边和未执行的路径。

## 测量与返回

每项主要比较使用 24 个配对区组，平衡顺序，预热单独进行，计时调用串行执行。Qwen 计时将 `--capture` 换为 `--timing`，每次调用只运行一遍，使用新的输出路径。测量受影响内核每次调用的跨度、部分注意力和 first256 端到端耗时。保留 first128 和同对象对照，包含两次迭代的 decode residual 以及带精确数值比较的持久化 GEMM。报告配对中位差、95% 的整区组 bootstrap 区间（10,000 次抽样）、各组失败和剔除的轨迹。保留加载哈希、原始样本、轨迹、正确性结果和版本元数据。评审正确性、设备延迟和整体回归后再决定是否修改默认设置。
