# S311 起手：N-G13（非连续操作数每次整块摊平）的实况与收口

- 日期：2026-12-31
- 基线：`v0.1.465`（`0897834`）
- 入站条目：issue #7 / N-G13，正文称 profile 里「转置视图」112.3 ms/次，建议加 strides 分支或 `linear_t(x, w)`
- 结论：**这条功能缺口在 0.1.432 就已经修了（`ops.linear_transposed`）**；112 ms 的代价不在 `matmul` 里，而在 `w.t()` 本身。不改代码，改调用方。**release 实测 16x**；本版不改代码、不发号。

> 修订记录：本文第一版用 `moon run … --target native`（**debug** 构建）量出 `linear_transposed` 22.0 ms / 1.79 GB/s，并据此写「已经到这台机器的流式上限」。同一段代码加 `--release` 后是 1.89 ms / 20.75 GB/s —— **绝对值是构建方式的函数，不是机器的**。debug 号不能用来判「到没到上限」，下面全部换成 release 号。

## 一、先查实现，别猜

| 位置 | 事实 |
|---|---|
| `ops/matmul.mbt` | `matmul` 直接取 `a.data` / `b.data`，**没有 `contiguous()` 调用，也没有 strides 分支**；rank-2 分三条（`m==1` → `matvec_into`，`m<=64` 逐行走，否则 `transpose2d`+`matmul_kernel`） |
| `ops/matmul.mbt:236` | `matvec_into` 已是八行一组、全程 `unsafe_get`/`unsafe_set`，注释记「单行 11.7 GB/s、八行 24.1 GB/s，实测流式上限 24.7 GB/s」 |
| `tensor/view.mbt:189` | `Tensor::transpose` 是**物化拷贝**：`permute_data` + `tracked_output`，注释原文「Swap two dimensions, materialising the permutation」；rank-2 走 16x16 分块 |
| `tensor/view.mbt:215` | `Tensor::t()` 只是 `transpose(0, 1)`，rank≠2 报 `t() expects a rank-2 tensor` |
| `ops/matmul.mbt:700` | `linear_transposed(x, w, bias)` 自 **0.1.432** 存在；0.1.438 起是正式图节点（`dX = G @ W`、`dW = Gᵀ @ X` 直接读 `[out, in]` 缓冲，训练也不再物化） |
| `nn/linear.mbt:67` | `nn.Linear::apply` 已经走 `@ops.linear_transposed(flat, self.weight, self.bias)` |

所以「matmul 对非连续操作数每次调用整块摊平」这个描述在本仓不成立：**摊平发生在调用方写 `.t()` 的那一刻。**

## 二、release 实测（0.1.465，`--target native --release`，20 次取最快、5 轮取最小）

形状取下游真形状：minimind-3 的 lm_head，`V=6400, D=768`，f64 权重 39.3 MB。

| 做法 | 单次微秒 | 有效带宽 |
|---|---|---|
| `w.contiguous()`（纯拷贝基线） | 31 280 | 2.51 GB/s |
| `w.t()` 单独 | 25 550 | 3.08 GB/s |
| `linear(x, w.t(), None)` | 30 198 | — |
| `linear(x, 预转置副本, None)` | 1 895 | 20.75 GB/s |
| `linear_transposed(x, w, None)` | 1 895 | 20.75 GB/s |

读法四条：

1. **16x 已经在手**：`linear_transposed` 1.895 ms 对 `linear(x, w.t())` 30.2 ms，forward 逐位相同（`worst abs diff = 0`，`ops/linear_route_sprint275_wbtest.mbt`）。
2. **积本身已经贴着天花板**：20.75 GB/s 对同文件注释记的流式上限 24.7 GB/s（84%）。decode 的投影不是算得慢，是读权重读满带宽。
3. **贵的是拷贝，而且拷得不比纯拷贝省**：`w.t()` 25.55 ms、`w.contiguous()` 31.28 ms —— 同一量级。两者都被 `Array::make(n, 0.0)` 的**全量填零**（39 MB 再写一遍）和「读+写两遍」拖住，所以 2.5~3 GB/s 而不是 20 GB/s。
4. **`t()` 占 `linear(x, w.t())` 的 84.6%** —— 这条路径 85% 的时间在搬一张马上要被读的权重。

## 三、试过但没留下的两个改法

- **省掉填零那一趟（`UninitializedArray::make`）**：`C:\Users\Administrator\.moon\lib\core\builtin\pkg.generated.mbti` 里 `UninitializedArray::make` 存在，但**没有到 `Array[T]` 的公开转换**（只有 `at` / `set` / `*_view`），`let out : Array[Double] = UninitializedArray::make(n)` 直接 `Error: [4014]`。按第二节第 3 条，这一趟值 ~13 ms（39 MB / 3 GB/s），但省它要改 `Tensor.data` 的容器类型，属架构改动。
- **分块 16 → 64**：debug 下 98.2 → 109.3 ms（更差），且同一轮 `w.contiguous()` 从 48.8 漂到 60.2 ms —— 噪声大于效应；已回滚到 16。release 下未重测（不在本版范围）。

## 四、跨运行时复核（csiv-mbt 0.3.3，用户点名）

- `moonx scripts/csiv.mbtx flow gate --project D:\forMoonbit\torch.mbt --slots '<七维 + 层数据>'` → **verdict=pass**，`ledgerHead=e1e74e8e…`；`laws` 与 `fail` 两节点红，但 `flows/flows.mbt:131/154` 把两者声明为 `report-only`（只有 `thr`/`h` 是 `must-pass`），所以 pass 是设计内，**不是门禁虚设**。
- `invoke --name metrics.health` 用同一组七维复算：**H=0.0847、band=alert，与 Python 侧 `csiv_runtime` 一字不差**（含 normalized、weightsUsed、thresholdsUsed、actions 两条）。这条是「换实现还算同一个数」的可复算证据。
- `heal guard --root D:\forMoonbit\torch.mbt` 四门：G03 版本一致（`moon.mod = 0.1.465`）绿；G01 红（torch 不是技能根，无从重生成，属**不可判**）；G02 棘轮「没看」；**G04 红但属误报** —— `governance.docs` 拿 csiv 自己的注册表（83 个算子）去核 torch 文档里的「20 个算子」「52 个算子」等历史句，9 处全错配。跨项目用 `--root` 时这条应当只核本项目事实；已记为 csiv 侧缺陷（本次不改 skill 副本）。

## 五、判据与结论

- 仓库回到 `v0.1.465` 干净树（`tensor/view.mbt` 无改动，临时 bench 包已删），**本版不发号**：`linear_transposed` 与 `matmul(x, w.t())` 本来就逐位相同，性能差不上测试，拿版本号装 bench 不划算。
- 入站回复草稿：`.csiv/upstream/replies/i-7.md`（`fixedIn 0.1.432`，验证指向 `ops/linear_route_sprint275_wbtest.mbt`），**未外发**。
- 下一版候选按第二节重排：积已经 84% 贴天花板，**唯一还在的 2x 是「少搬一半字节」→ #15 f32 权重存贮**；`#2` BLAS/SIMD 在 20.75 GB/s 下收益有限，排在其后；`#3` 计算位宽等 f32 落地再说。
