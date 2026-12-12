# Ascend 910B2 DSA-RP 内存布局实验

[实验索引和运行说明](../../../../en/dev/passes/dsa-rp-catalogue/README.md)收录了布局、编译器版本、计时协议、对照组和输出校验记录。中英文索引共用同一份原始数值。

| 问题 | 数据 |
| --- | --- |
| 默认布局有哪些潜在的跨流水线冲突？ | [筛选与实测目录](../../../../en/dev/passes/dsa-rp-catalogue/survey/catalogue.csv)、[八类模式](../../../../en/dev/passes/dsa-rp-catalogue/survey/pattern-round/patterns.csv) |
| 强制布局、贪心和局部搜索的差距有多大？ | [31 个内核与形状组合的四组轮换实测](../../../../en/dev/passes/dsa-rp-catalogue/four-way/timings.csv)、[配对区间与同一二进制对照](../../../../en/dev/passes/dsa-rp-catalogue/four-way/contrasts.csv) |
| 新的识别规则如何改变布局？ | [DSpark 和低延迟 Q 投影的对比](../../../../en/dev/passes/dsa-rp-catalogue/hc-lowlat/catalogue-followup.csv)、[新增边与可执行文件摘要](../../../../en/dev/passes/dsa-rp-catalogue/hc-lowlat/verification.json) |
| 新识别器的实际耗时是多少？ | [92 行具名内核计时](../../../../en/dev/passes/dsa-rp-catalogue/stock-vs-dsa/all-named-kernels.csv)、[模型 prefill 与 decode 入口](../../../../en/dev/passes/dsa-rp-catalogue/forwards/forwards.csv) |
| Qwen 修复验证了哪些输出？ | [两个 prefill 入口的参考输出校验记录](../../../../en/dev/passes/dsa-rp-catalogue/row-expand/verified/validation.json)、[生产分支移植验证](../../../../en/dev/passes/dsa-rp-catalogue/row-expand/production-port.json) |

四组轮换实验采用较早的贪心版本。后续默认规划器与 DSA-RP 的对比在同一编译器版本 `bc58cb37` 上执行。具名内核表给出工作核时间，单位为微秒。模型入口表给出整次调用的时间，单位为毫秒。比较请使用同一轮实验的配对数据。Qwen 八层 decode 在同一二进制重复运行时也出现输出差异，因此该组结果仅记录执行情况。

[实验脚本](../../../../../tests/benchmarks/dsa_placement)包含默认布局筛选、强制改址、四组轮换、模型入口以及 Qwen decode 测量。设备任务通过 TaskQueue 提交。无需设备的[布局回放](../../../../../tests/benchmarks/dsa_placement/replay/check_placements.py)可对 23 个程序的 158 个函数核对地址分配后的 IR 摘要。预期值取自包含行广播加法修复的 `57285bf0`。
