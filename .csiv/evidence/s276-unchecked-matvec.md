# S276 / 0.1.431：把无检查访存扩到单行 `matvec`，修回 PC-1 缩放带

## 1. 起因：0.1.430 的 CI Bench 作业红在 PC-1

v0.1.430 的 commit `24fb224` 推上去后，GitHub Actions：

- CI run `52680472365`：9 个作业里 8 个绿，惟 **Bench + memory probe (ubuntu)** 红；
- 失败行（`Performance commitment gate`）：`PC-1.matmul.wasm scaling matmul, 8x flops (wasm): ratio=2.77x，承诺带 [4, 12.5] ← 违约`；
- Release run `52680472428`：success，mooncakes `0.1.430` build success（所以版本已发出，不能改写 tag，只能向前修）。

根因不是复杂度退化，而是**缩放行的分子分母走了两条不同路线**：

- `cmd/bench/main.mbt::scaling_section` 的 `scaling matmul, 8x flops`：small = `64×64 @ 64×64`（`m = 64 <= 64`，走逐行 `matvec_into`），big = `128×128 @ 128×128`（`m = 128 >= 65`，走 4×4 tiled）。
- 0.1.430 只把 tiled 内核的 8 次读 / 16 次写改成 `unsafe_get` / `unsafe_set`，wasm 上 big 快了约 3 倍；small 的 `matvec_into` 仍带越界检查、耗时没变。big/small 从约 8 掉到 2.77，跌出下界 4。
- 本地复现（`cmd/tileprobe` 临时探针，wasm release，9 轮取最小）：small 414.0 µs、big 1159.8 µs、ratio 2.80。

## 2. 修法：两条路同步去掉越界检查，不放宽承诺带

`ops/matmul.mbt::matvec_into`：

- `p + 8 <= kk` 的八行块：`x[x_off+p..p+7]` 八次读、`bd[b0+j..b7+j]` 八次读、`out[o_off+j]` 的读与写全部换成 `unsafe_get` / `unsafe_set`；
- `p < kk` 的余数循环：`x`、`bd` 的读与 `out` 的读改写同样处理；
- 索引不变式：`p + 8 <= kk` 保证八步 `p..p+7` 与八个 `b` 行都在各自缓冲内；`j < n` 保证 `o_off + j` 在一行输出内、`b_base + j` 在一行 `b` 内；`o_off` / `x_off` 由调用方（`m = 1`、`2 <= m <= 64` 逐行、批量偏移）保证落在缓冲区。
- 数学不变：表达式仍是 `out + v0*b0 + … + v7*b7` 的左结合链，每项按 `p` 升序加进 `out[j]`，结果与逐项 `p` 升序求和**逐位相同**。

不改 `docs/perf-baseline.json` 的 `scaling.matmul = [4, 12.5]`：缩放带是承诺，不是噪声来源。
两条路都去掉检查后，比例自然回到带内。

## 3. 实测（同会话 A/B，先 `git checkout HEAD -- ops/matmul.mbt` 测 0.1.430，再换回 0.1.431）

| 形状 / 路径 | 0.1.430 | 0.1.431 | 倍数 |
| --- | --- | --- | --- |
| wasm `[64,64] @ [64,64]`（`m <= 64` 逐行 `matvec`） | 436.5 µs | 244.6 µs | 1.78× |
| wasm `[1,768] @ [768,768]`（单行 `matvec`） | 712.5 µs | 428.0 µs | 1.66× |
| wasm `[128,128] @ [128,128]`（tiled，本版代码路径未改） | 1267.2 µs | 1135.9 µs | 噪声 |
| native `[64,64] @ [64,64]` | 182.8 µs | 81.1 µs | 2.25× |
| native `[1,768] @ [768,768]` | 336.4 µs | 167.8 µs | 2.00× |
| native `[128,128] @ [128,128]`（未改路径） | 1119.0 µs | 857.9 µs | 噪声/频率 |
| PC-1 缩放比 wasm（big / small） | 2.90（CI 2.77） | 4.64 | 回到 [4, 12.5] |
| PC-1 缩放比 native | 6.12 | 10.57 | 带内 |

（另一次独立 wasm 复测：small 244.6 µs、big 1135.9 µs、ratio 4.64，与第一次 4.76 同向。）

## 4. 用例（`ops/matvec_unchecked_sprint276_wbtest.mbt`，4 条）

- `[1, 19] @ [19, 5]`：八行块跑两次 + 3 步余数，每个输出与按 `p` 升序手写和**逐位相同**。
- `[1, 7] @ [7, 3]`：`k < 8`，只走余数循环，逐位相同。
- `[2, 1, 3] @ [3, 4]`：批量 `m = 1` 两批各自落在 `o_off` 的 0 与 4 上，且两批互为相反数（读取第 0 批两次会失败）。
- `[3, 5] @ [5, 2]`：`m <= 64` 逐行路，行输入偏移 `r*k` 与输出偏移 `r*n` 都对，逐位相同。

## 5. 教训

- **性能门禁的缩放比可能是跨内核的。** `matmul` 的小形状与大形状因 `m <= 64` 路由走不同内核，只提速其中一条会把「复杂度缩放」比值拽出承诺带；这不是把下界调低就能修复的，应该让两条路都去掉同一类开销。
- **已发布 tag 的 CI 红要向前修。** v0.1.430 的 Release 已成功发布到 mooncakes，tag 不重写；0.1.431 修复并让 CI 恢复全绿，docs/limits 与 benchmarks 同时记录事故与修复数字。