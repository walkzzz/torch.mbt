# S311 起手：N-G13（非连续操作数每次整块摊平）的实况与收口

- 日期：2026-12-31
- 基线：`v0.1.465`（`0897834`）
- 入站条目：issue #7 / N-G13，正文称 profile 里「转置视图」112.3 ms/次、建议加 strides 分支或 `linear_t(x, w)`
- 结论：**这条功能缺口在 0.1.432 就已经修了（`ops.linear_transposed`）**；112 ms 的代价不在 `matmul` 里，而在 `w.t()` 本身。不改代码，改调用方；剩余空间属 #15（f32 存贮）与 #2（BLAS/SIMD）。

## 一、先查实现，别猜

| 位置 | 事实 |
|---|---|
| `ops/matmul.mbt` | `matmul` 直接取 `a.data` / `b.data`，**没有任何 `contiguous()` 调用，也没有 strides 分支**；rank-2 分三条（`m==1` → `matvec_into`，`m<=64` 逐行走，否则 `transpose2d`+`matmul_kernel`） |
| `tensor/view.mbt:189` | `Tensor::transpose` 是**物化拷贝**：`permute_data` + `tracked_output`，注释原文「Swap two dimensions, materialising the permutation」；rank-2 走 16x16 分块（0.1.431 起） |
| `tensor/view.mbt:215` | `Tensor::t()` 只是 `transpose(0, 1)`，rank≠2 报 `t() expects a rank-2 tensor` |
| `ops/matmul.mbt:700` | `linear_transposed(x, w, bias)` 自 **0.1.432** 起存在；0.1.438 起它是正式图节点（`dX = G @ W`、`dW = Gᵀ @ X` 直接读 `[out, in]` 缓冲，训练也不再物化） |
| `nn/linear.mbt:67` | `nn.Linear::apply` 已经走 `@ops.linear_transposed(flat, self.weight, self.bias)` —— 本仓自己的层不付转置钱 |

所以「matmul 对非连续操作数每次调用整块摊平」这个描述在本仓不成立：**摊平发生在调用方写 `.t()` 的那一刻**，`matmul` 拿到的永远是一张连续副本。

## 二、同机复测（0.1.465，native，20 次取最快，5 轮取最小）

形状取下游真形状：minimind-3 的 lm_head，`V=6400, D=768`，f64 权重 39.3 MB。

| 做法 | 单次微秒 | 有效带宽 |
|---|---|---|
| `w.contiguous()`（纯拷贝基线） | 48 761 | 1.61 GB/s |
| `w.t()` 单独 | 90 817 ~ 98 153 | 0.80 GB/s |
| `linear(x, w.t(), None)` | 118 456 ~ 120 527 | — |
| `linear(x, 预转置副本, None)` | 29 176 | 1.35 GB/s |
| `linear_transposed(x, w, None)` | 20 684 ~ 21 958 | 1.79 GB/s |

读法三条：

1. **5.5x 已经在手**：`linear_transposed` 22.0 ms 对 `linear(x, w.t())` 120.5 ms，且 forward 逐位相同（`worst abs diff = 0`，见 `ops/linear_route_sprint275_wbtest.mbt`）。
2. **转置里一半是不可避免的**：纯拷贝 48.8 ms 说明「39 MB 搬一遍」本身就占掉 `t()` 的一半，跨步写再赔一半。想把 `t()` 做快，天花板是 48.8 ms，永远输给零拷贝的 22.0 ms。
3. **22 ms 已经是这台机器的流式上限**（1.79 GB/s，与纯拷贝的 1.61 GB/s 同量级）——**剩下的唯一杠杆是少搬一半字节或让内核并行**，即 #15（f32 权重存贮）与 #2（BLAS/SIMD），不是 N-G13 的范围。

## 三、试过但没留下的两个改法（都不是「没做」，是做了不划算）

- **`UninitializedArray::make` 省掉填零那一趟**：`Array::make(n, 0.0)` 在 39 MB 上先全量写一遍零。查 `C:\Users\Administrator\.moon\lib\core\builtin\pkg.generated.mbti`：`UninitializedArray::make` 存在，但**没有到 `Array[T]` 的公开转换**（只有 `at` / `set` / `*_view`），`let out : Array[Double] = UninitializedArray::make(n)` 直接类型不匹配（实测 `Error: [4014]`）。要省这一趟得改 `Tensor.data` 的容器类型，属架构改动，不塞进本版。
- **分块 16 → 64**：实测 `w.t()` 98 153 → 109 298 us（更差），且同一轮 `w.contiguous()` 从 48 761 漂到 60 241 us——**机器噪声大于块大小效应**，这个方向在这台机器上不可判。已回滚到 16。

## 四、判据与结论

- 仓库回滚到 `v0.1.465` 的干净树（`tensor/view.mbt` 未留改动，临时 bench 包已删），**本版不发号**：这条没有可断言的判据可留（`linear_transposed` 与 `matmul(x, w.t())` 本来就逐位相同，性能差不上测试），发一个只有 bench 的版本是把版本号花在噪音上。
- 入站回复草稿已出：`.csiv/upstream/replies/i-7.md`（`fixedIn 0.1.432`，`verify` 指向 `ops/linear_route_sprint275_wbtest.mbt`），**未外发**（`--submit` 才发，属外部动作）。
- 下一版的候选因此从「N-G13 收口」移开，落到真正还开着的两条：**#15 f32 权重存贮（decode 带宽砍半 ≈ 2x）**、**#2 BLAS/SIMD（内核并行）**。
