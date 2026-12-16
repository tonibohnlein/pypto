#### DeepSeek and Qwen kernel measurements on Ascend950PR

The largest gains came from [DeepSeek V4.1 Flash prefill index scoring](https://github.com/hw-native-sys/pypto-lib/blob/77d40edbc69c5d20232ec5f0c590e5fb41a4e16f/models/deepseek_v4_1_flash/prefill_indexer.py#L828). At the [library's N tile width of 128](https://github.com/hw-native-sys/pypto-lib/blob/77d40edbc69c5d20232ec5f0c590e5fb41a4e16f/models/deepseek_v4_1_flash/prefill_indexer.py#L1671-L1685), AutoLayout saved **50.99%** for one query per tile and **40.57%** for four. The generated PTO for each scorer went from one explicit `ttrans` site on the key path to zero. Each timing covers the pooled scoring helper with a standalone caller, 1,024 query rows, 32 heads and 1,024 score columns. Query preparation and top-k selection are outside the timed region.

| Queries per tile | N tile width | Default µs | AutoLayout µs | Time saved | Paired 95% interval |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 5,755.37 | 2,820.64 | 50.99% | 50.73% to 51.26% |
| 4 | 128 | 1,794.30 | 1,066.43 | 40.57% | 40.36% to 40.77% |
| 4 | 32 | 2,684.66 | 1,768.31 | 34.13% | 34.09% to 34.17% |
| 4 | 64 | 3,070.57 | 1,267.61 | 58.72% | 58.66% to 58.78% |
| 4 | 96 | 2,135.65 | 1,204.12 | 43.61% | 43.44% to 43.78% |

The last three rows sweep manually chosen widths. Both strategies use the same tile size within each row. N=64 gives the largest relative saving, while N=128 gives the lowest measured latency.

| Other measured work | Default µs | AutoLayout µs | Time saved | Paired 95% interval | Verdict |
|---|---:|---:|---:|---:|---|
| Qwen3-14B A8W8 gate projection stripe | 334.41 | 305.60 | 8.61% | 8.26% to 8.97% | Faster |
| DeepSeek V4.1 [vision MLP gate/up](https://github.com/hw-native-sys/pypto-lib/blob/77d40edbc69c5d20232ec5f0c590e5fb41a4e16f/models/deepseek_v4_1_flash/vision.py#L379-L385) (225 × 1,024 × 5,632) | 1,086.08 | 1,012.70 | 6.76% | 6.57% to 6.94% | Faster |
| DeepSeek V4.1 vision MLP down (225 × 2,816 × 1,024) | 615.78 | 594.85 | 3.40% | 3.23% to 3.57% | Faster |
| DeepSeek V4 Flash MTP prefill SWA QK/PV block | 61.90 | 61.06 | 1.12% | −2.76% to 5.01% | Unresolved |
| DeepSeek V4 Flash MTP [sparse decode test](https://github.com/hw-native-sys/pypto-lib/blob/77d40edbc69c5d20232ec5f0c590e5fb41a4e16f/models/deepseek_v4_flash_mtp/decode_sparse_attn_swa.py#L389) | 200.71 | 200.75 | −0.04% | −1.28% to 1.21% | Unresolved |

The [Qwen gate](https://github.com/hw-native-sys/pypto-lib/blob/77d40edbc69c5d20232ec5f0c590e5fb41a4e16f/models/qwen3_14b/prefill_fwd_a8w8.py#L617) covers 32 tokens and one 128-column stripe over 40 K tiles. In each strategy the isolated Cube and Vector binaries matched those of the parent by SHA-256. The parent failed on its first dispatch, so its latency remains unknown. The vision projections (M × K × N) and MTP prefill block also use standalone callers. The sparse decode row measures the library test entry point.

These comparisons use the paired protocol above, with one physical card per comparison. The gate and sparse decode each used one frozen input. The remaining cases used two. The control bands were ±4.05% for MTP prefill, ±1.77% for sparse decode and ±1% elsewhere. Device wall time gave the same verdicts. Ten additional Qwen GDN controls produced identical in-core binaries and caller C++ under both strategies.
