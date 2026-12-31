# S303 — KV cache 追加不再重拷历史：`Tensor::slice_assign`（0.1.458）

> 任务号取 S303 而非 S299：`feat/slice-assign` 分支一周前由本线起，落款原本写 S299，但
> 0.1.454–0.1.457 的另一条线（perf/gate）已连用 s299–s302 四个证据文件，同号会撞。此处按
> `.csiv/evidence/` 现有最大号 +1 顺延。

## 问题与方向

下游 `moonmind` 的解码循环每步都要往 KV cache 里追加一段新 K/V。在 0.1.457 之前，这条路径只有
`concat` 一种写法：

```
cache = concat([cache, new_kv], dim = seq)     // 每步把已有历史整块重拷一遍
```

`hd = 96, S = 22` 的形态下，第 t 步要搬 `t * 96` 个数才能写进 96 个新数，写入量随步数平方增长。
`Tensor::slice_assign`（N-G14 / issue #8）给的是就地写：目标张量预分配到时域上限，每步只把新段
写进 `[offset, offset + len)`。本版把它从分支合入主线。

## 实现

`tensor/slice_assign.mbt`（116 行）：`slice_assign(dst, src, dim, offset) -> dst`。

- 两侧同秩；除 `dim` 外逐维相等；`src.shape[dim] <= dst.shape[dim]`；`dim` 可负（从右数）。
- **写入区先判界，再动数据**：`offset < 0` 或 `offset + len > dst.shape[dim]` 直接
  `InvalidArgument`，不留半截写入（旧 concat 路径没有「写一半失败」这种状态，就地写有）。
- **`offset + len` 用 Int64 求和**（`offset.to_int64() + len.to_int64() > shape[d].to_int64()`）。
  原实现是 Int32 相加：`offset = 2147483647, len = 3` 时和在 Int32 里回绕成负数，判据为假，
  带着回绕后的下标进拷贝循环 —— 要么 panic，要么平移到别处静默错写。这是合入前复核抓到的
  真问题，不是风格问题。
- 同 dtype 纯拷贝；跨 dtype 走 `dst.dtype.cast_value`（f64 → f32 的那一份，不是 f64 的那一份）。
- 任一侧 `requires_grad` → `InvalidArgument`。不建节点，也不切断 tape —— 后者是 N-G12 的教训：
  静默断图比报错更难查。反向要写，是另一版的事（见 `docs/limits.md`）。
- 末尾 `mark_modified()` 推版本计数，让下游的「内容变了」判据看得见这次写。

`ops/slice_assign_concat_wbtest.mbt` 用对拍证明等价：预分配 + 逐步 `slice_assign` 与每步
`concat` 逐位相同（含连续两次追加）。

## 测试与门禁

- `tensor/slice_assign_wbtest.mbt` 5 条：就地写返回 dst / 负 dim + dtype 取整 / 七条拒绝且拒绝后
  dst 仍全 0 / 拒 grad / 版本计数。
- `ops/slice_assign_concat_wbtest.mbt` 2 条：单次追加与两次追加的对拍。
- `moon test -p walkzzz/torch/tensor` **167/167**（改前 160）；`moon test` 全仓 **1835/1835**
  （改前 1829）。
- `moon check --deny-warn` 默认目标与 `--target native` 均 0 warning。
- `quality_gate.ps1 -QualityOnly` **37/37** 两次（feat 提交后、`used` 行登记后）。

## 定向破坏（5 处，全部针对 `tensor/slice_assign.mbt`）

| # | 改动 | 首轮 | 补强后 |
|---|---|---|---|
| M1 | 界内判定退回 Int32 相加 | 杀 | — |
| M2 | 去掉 `requires_grad` 拒绝（`if false`） | 杀 | — |
| M3 | 拷贝源偏移丢成 `src.data[k]` | 杀 | — |
| M4 | 跨 dtype 分支不取整 | **存活** | 杀 |
| M5 | 去掉 `mark_modified()` | 杀 | — |

M4 存活的原因是真缺陷级的：原 dtype 用例里 `Tensor::from_data([0.1], [1])` 的默认 dtype 就是
**F32**，与 F32 目标同 dtype → 走「纯拷贝」分支，**跨 dtype 的 `cast_value` 分支一条用例都没
覆盖**。补的用例：`cross = zeros([2], dtype=F32)`，`cross.slice_assign(from_data([0.1], [1],
dtype=F64), 0, 0)`，断言 `cross.data[0] == F32.cast_value(0.1)` 且 `!= 0.1`。补后 M4 转红，5/5。

「突变存活 ⇒ 补用例」在这里还顺带回答了一个覆盖率看不见的问题：分支被走过 ≠ 结果被区分。

## 性能（`cmd/slicebench`，`--target native --release`）

| 形态 | `concat` 每步 | `slice_assign` 每步 | 倍数 |
|---|---|---|---|
| hd=96, S=22 | 0.266 ms | 0.0057 ms | 46× |
| hd=64, S=12 | 0.118 ms | 0.0042 ms | 28× |

**一处更正**：分支原来登记的是 `12.59 → 0.0076 ms`（1662×）与 `5.16 → 0.0053 ms`（973×）。
在 0.1.457 上重跑，`concat` 的绝对耗时已经降了一个量级（0.1.444–0.1.457 的索引/拷贝内核改动），
倍数随之压缩。12.59 ms 对应约 47× 的额外开销，只可能是旧构建读数。CHANGELOG 与 roadmap 已按
重测值改写。

方法论：**倍数会说谎，字节不会**。46× 和 1662× 都能被「1.1 MB 对 48 KB」解释，但只有字节数
是不依赖构建状态的 —— 复核性能声明时先对字节，再看倍数。

## 门禁与发布

- tag `v0.1.458` → `23beefc`，`git push --atomic origin main refs/tags/v0.1.458` 成功；
  `feat/slice-assign` 用 `--force-with-lease` 更新（rebase 后远端旧 tip 需要覆盖）。
- CI `52879192049`（main）**9/9 success**；Release `52880463223` **4/4 success**
  （Verify release candidate / GitHub Release / Publish to mooncakes.io / Install the published module）。
- 注册表 `https://mooncakes.io/api/v0/modules/walkzzz/torch`：`latest_version = 0.1.458`、
  `build_status = success`、`0.1.458` 在册且 `yanked = false`。

## 未纳入本版

- `slice_assign` 反向（`requires_grad` 一侧直接拒绝，见 `docs/limits.md`）。
- `docs/usage.md` 未加用法示例（README 的 tensor 行已加）。
- `feat/rms-norm`（RMSNorm G-03）仍在分支上，未合入。
- `nn/checkpoint.mbt` 丢 BatchNorm running 统计（S268 遗留）：要修得给 `Module` trait 加
  `buffers`/`buffer_names`，MoonBit trait 无默认实现 → 会打断所有下游自定义模块的编译，等拍板。
