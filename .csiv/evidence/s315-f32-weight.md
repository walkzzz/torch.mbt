# S315 — decode 投影的 f32 权重通路（0.1.469）

对应入站缺口 `#15 G-04`：「decode 阶段 f32 权重仍是 8 字节/元素」。本文件记录这一片
**怎么量的、量出了什么、什么没留下**，数字与方法分开写，因为这台机器的绝对值不可复现。

## 1. 起点与假设

`linear_transposed` 在 release 下已跑到 **1.895 ms / 20.75 GB/s**（`V=6400, D=768`，
f64 权重 39.3 MB），对 `ops/matmul.mbt` 注释记的流式上限 24.7 GB/s 是 84%。于是假设：
decode 投影已贴带宽天花板，唯一还剩的那一档是「少搬一半字节」，理论上 2x。

## 2. 一并对照三档（关键：只换存贮不算换）

同一个形状、**同一轮内**量三条路（`cmd/f32wbench`，`--target native --release`，测完即删）：

| 内核 | 存贮 | 累加 | 12 轮每轮比值（对 f64 基线） |
| --- | --- | --- | --- |
| `linear_transposed` | f64 | f64 | 基线 |
| `linear_transposed_f32`（首版） | f32 | **f64**（每元素先 `to_double`） | 0.54–2.74，均值 1.51 |
| `row_f32acc`（局部变体） | f32 | **f32**（`Float` 八路累加器） | 全部 > 1.45，均值 2.00 |
| `linear_transposed_f32`（定稿） | f32 | f32 + 每次调用摊平一份输入 | 全部 > 1.25，均值 1.56，最好 2.11 |

**结论一**：只把存贮换成 f32、累加仍走 f64，比值落在 1.0 上下并且抖动到 0.54——
省下的一半字节被「每个元素一次 `to_double` + 一次 8 字节乘法」按元素吃回去。
**收益不在存贮宽度，在累加宽度。**

**结论二**：定稿版比局部变体低一档（1.56 vs 2.00），差额是每次调用摊平输入的
`rows × k` 那份 `Array[Float]`。decode（`rows = 1`）时这份分配是 768 个 float，
换来内层不再做任何转换；批量时它随 `rows` 增长，因此这条路的定位就是 decode。

## 3. 为什么不报绝对耗时

同一份代码、同一形状，一小时内：

| 时刻 | `linear_transposed` | 有效带宽 |
| --- | --- | --- |
| 首轮 | 1.895 ms | 20.75 GB/s |
| 中段 | 3.29 ms | 11.94 GB/s |
| 中段 | 4.02 ms | 9.78 GB/s |
| 末段 | 5.20 ms | 7.56 GB/s |

绝对值跟着机器状态走（温度/降频/后台），**任何拿两个时刻的绝对数相除得到的加速比都是
温度曲线**。所以测量协议改成：每一轮先量基线再量变体，取比值的区间；漂移在比值的
分子分母上同时发生。

## 4. 精度口径

- 权重只在 `F32Weight::from_tensor` 那一次按 f32 舍入；之后每次前向读的就是这一份。
- **累加全程 f32**：八个 `Float` 累加器，写回输出时才 `to_double`。这是本条路的取舍，
  也是它快的原因。
- 实测：`in=64` 相对误差 **1.06e-6**（权重 ±0.094、输出量级 0.56，即绝对 6e-7）；
  用例卡 2e-6。权重取 0.125 网格（f32 精确）时与 f64 路径**逐位相同**——这条用例同时
  证明「差只可能来自舍入」，而不是内核写错了。

## 5. API 与边界

`ops/f32_weight.mbt`：

- `F32Weight{rows, cols, data: Array[Float]}`，`from_tensor` / `to_tensor` / `rows` /
  `cols` / `numel` / `bytes`。
- `linear_transposed_f32(x, weight, bias)`：语义与 `linear_transposed` 相同（`x` 末维
  `in`、输出末维换 `out`、`bias` 可选按 `x.dtype` 舍入后相加）。
- **不进图、不接反向**：`x.requires_grad` 且梯度启用时抛
  `linear_transposed_f32 needs a detached input: an f32 weight has no gradient`，
  而不是静默断链。
- 不进 `nn.Linear`：`nn.Linear` 持的是 `Tensor`，要换得改所有下游 `Model` 的结构。
  这一片只交付「调用方愿意改一行」的场景，理由见 §6。

## 6. 没留下 / 没做

- **把 `Tensor.data` 换成 f32 容器**：全库 1800+ 用例、每个算子都直接读 `Array[Double]`，
  是跨全仓口径变更，不是一片能收的增量。
- **`UninitializedArray::make` 省掉填零**：core 没有到 `Array[T]` 的公开转换，编译期
  `Error: [4014]`，做不了。
- **`permute_data` 分块 16 → 64**：debug 下 98.2 → 109.3 ms，更差且噪声更大，已回滚 16。
- **`w.t()` 做快**：天花板是纯拷贝，永远输给零拷贝的 `linear_transposed`（`.t()` 25.55 ms
  / 3.08 GB/s，实测 16x 差距）。见 `s311-ng13-layout.md`。
- **f32 累加进主路径**：不做。`linear_transposed` 的 f64 精度是训练侧依赖的口径，
  精度换速度只在 decode 这条推理专用入口上开一个口子。

## 7. 判据

- 新增 `ops/f32_weight_wbtest.mbt` 8 条：逐位相同（0.125 网格）/ 一般权重 2e-6 /
  `bytes == 19_660_800` 对 f64 `39_321_600` / `[2,3,8]` 只换最后一维 /
  `rows 33..64` 无回退缺口（与手写双循环对拍；`linear_transposed` 在这一档会回退到
  `matmul(x, w.t())`，f32 路没有回退分支，所以必须自己测）/ bias 在乘加之后 /
  四种拒绝消息逐字 / `to_tensor` 往返保留 f32 值。
- `ops` 557 → 565（+8）、全仓 native 1876 → 1884（+8），全绿。
- 定向破坏 1 处 **4 杀**：把 `linear_row_f32_into` 第一路累加器的 `* v` 去掉
  （`a0 = a0 + wd.unsafe_get(w0 + p)`）→ 逐位相同 / `rows 33..64` 手写对拍 / bias /
  一般权重四条同时红（`0.5 != 1` 等），回滚后 565/565。

## 8. 发布与外部核验

- tag `v0.1.469` → `3b69edb`，`git push --atomic origin HEAD:main refs/tags/v0.1.469` 一次成功
  （`cfa7280..3b69edb`）。
- CI `53081616597` **success**（4m56s）；Release `53081616638` **success**（5m41s）。
- 注册表 `https://mooncakes.io/api/v0/modules/walkzzz/torch` → `latest_version = 0.1.469`。
- 本地门禁 `quality_gate.ps1 -QualityOnly` **37/37**，在 feat 提交后、release 行提交后各跑一次，
  两次都是 37/37（本版没有出现 AGENTS.md 里记的「bump 后两红」——CHANGELOG 块与 roadmap
  顶部版本同一提交内改完）。

## 9. 对 `#15 G-04` 的答复（未外发）

这不是「f32 省一半字节就快一半」。同轮三档对照说明：**只换存贮不兑现（1.0x 上下），
存贮与累加一起下到 f32 才兑现（1.25–2.11x，均值 1.56x）**。下游 profile 里 ffn 桶
19 GB/s 的机器上，值得换的是运算精度而不是容器；这条通路不改 `Tensor`，也不改
`nn.Linear`，调用方要自己把 decode 那一步接到 `linear_transposed_f32` 上。

## 10. 本版留下的窗口

- `F32Weight` 与 `nn.Linear` 不兼容（后者持 `Tensor`）。下游要用，得在 `Model` 里把 decode
  那一步单独接出来；若要连 `nn` 一起支持，需要先决定 `Linear.weight` 是否允许两种容器。
- 定稿版比免摊平的局部变体低一档（1.56 vs 2.00），差额就是每次调用的输入摊平。decode
  `rows=1` 时这份开销是 768 个 float；批量前向会放大，这条路的定位因此写明是 decode。
- 本机吞吐仍不可复现（§3），所以「20.75 GB/s 是否已贴上限」这个结论只在本次会话内成立；
  要判定真实上限，需要在空闲机器上重跑 `matvec` 与这条 f32 通路。

