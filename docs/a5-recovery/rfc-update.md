### Physical Ascend950PR follow-up with fixed caller layouts

How much can layout selection save when the caller keeps its existing tensors? On Qwen Gated DeltaNet (GDN) at 1,024 tokens, AutoLayout reduced effective latency by **7.15% for the layer** and **4.09% for the block**. Both strategies received the same inputs and weights with the same physical layouts. These gains required no loader changes or weight prepacking.

This follow-up uses the [A5 development branch at 2851f7051](https://github.com/tonibohnlein/pypto/commit/2851f7051ee3d98c858868f36da28ed057977891), which extends the implementation in #3539. It adds choices for how Vector producers supply Cube consumers, including writing NZ directly in UB where legal. The measurements compare the full strategies and do not isolate any one rewrite.

| [PyPTO-Lib Qwen GDN](https://github.com/hw-native-sys/pypto-lib/tree/77d40edbc69c5d20232ec5f0c590e5fb41a4e16f/models/qwen3_8_27b) | Default µs | AutoLayout µs | Time saved | Paired 95% interval | Verdict |
|---|---:|---:|---:|---:|---|
| `gdn_block` | 1,973.89 | 1,893.19 | 4.09% | 3.82% to 4.36% | Faster |
| `gdn_layer` | 1,112.30 | 1,032.77 | 7.15% | 6.80% to 7.49% | Faster |
| `wy_fast` | 172.06 | 87.92 | 48.90% | 48.17% to 49.63% | Faster |
| `chunk_o` | 244.73 | 230.65 | 5.75% | 5.44% to 6.06% | Faster |
| `chunk_h` | 111.37 | 107.16 | 3.66% | 0.62% to 6.71% | Unresolved |
| `solve_tril` | 470.17 | 472.95 | −0.60% | −1.08% to −0.11% | Unresolved |

The stages overlap with the layer and block. Their savings cannot be added or extrapolated to whole-model speedups. Device wall time gives the same four wins and two unresolved comparisons, with 6.85% saved for the layer and 4.03% for the block.

**Measurement protocol.** We compiled each entry with `Default` and `AutoLayout` for Ascend950, ONBOARD, the PYPTO memory planner, PTOAS 0.80 and CANN 9.3.0-beta.1. Outputs matched bit for bit between strategies and passed the library reference checks. Effective latency spans the start of the first on-device orchestration or scheduling event to the end of the last. Each of 12 balanced blocks included both strategies and a repeat of the Default binary, with 10 warmups and 12 timed dispatches per arm. The block entry used one frozen input and the other entries used two each.

Times are means of per-block medians. Time saved is the mean paired percentage reduction. A result must clear a symmetric noise band with its entire two-sided 95% Student t interval. The band uses the larger of 1% and the farthest endpoint of the repeat-Default interval (5.32% for `chunk_h`, 1% elsewhere). Intervals describe within-run variation for each case on one card.
