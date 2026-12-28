# S235 / 0.1.388 证据：GRU 的前向从没被「算对」过，只被「动过了」

日期：2026-12-28 · 任务：S235 · 版本：0.1.388 · 线：src

## 1. 变异扫描（`moon test --target native` 为杀死口径）

三批十七个面。

| 面对 | 文件 | 候选 | killed | survived | 状态 |
|---|---|---|---|---|---|
| 张量乘法 | `ops/einsum.mbt` | 33 | 33 | 0 | ok |
| 索引 | `ops/index.mbt` | 31 | 31 | 0 | ok |
| 归约 | `ops/reduce.mbt` | 16 | 16 | 0 | ok |
| 归一化 | `nn/norm.mbt` | 19 | 19 | 0 | ok |
| 注意力 | `nn/attention.mbt` | 6 | 6 | 0 | ok |
| 卷积 | `ops/conv.mbt` | 91 | 87 | **4**（`:226` `:267` `:279` `:305`，全判等价） | ok |
| 逐元素 | `ops/elementwise.mbt` | 18 | 18 | 0 | ok |
| Transformer | `nn/transformer.mbt` | 2 | 2 | 0 | ok |
| nn 卷积层 | `nn/conv.mbt` | 2 | 2 | 0 | ok |
| 组合 | `nn/sequential.mbt` | 0 | — | — | **insufficient-data**（rc=3） |
| 比较 | `nn/compare.mbt` | 2 | 2 | 0 | ok |
| BatchNorm1d | `nn/batchnorm1d.mbt` | 3 | 3 | 0 | ok |
| GroupNorm | `nn/groupnorm.mbt` | 5 | 5 | 0 | ok |
| **RNN/GRU** | `nn/rnn.mbt` | 6 | 4 | **2**（`:89` `:90`） | ok |
| 池化层 | `nn/pool.mbt` | 2 | 2 | 0 | ok |
| 模块列表 | `nn/module_list.mbt` | 2 | 2 | 0 | ok |
| dtype | `core/dtype.mbt` | 6 | 6 | 0 | ok |

共 244 个候选。`nn/sequential.mbt`（1441 B）射程内只有转发，0 候选判 `insufficient-data`。

## 2. 真缺口：`nn/rnn.mbt:89` `:90` 的门切片位置

```text
:89  @ops.narrow(gx, 1, 2 * hidden, hidden)
:90  @ops.mul(r, @ops.narrow(gh, 1, 2 * hidden, hidden))
```

两处的 `2 * hidden` 改成 `2 / hidden` 都存活。`hidden = 4` 时切片偏移从 `8` 变成 `0`：
候选门 `n` 于是吃到 z 门那一片投影。既有用例 `nn/nn_wbtest.mbt:468`
（「gru cell updates the state and trains」）问的是五件事 —— 形状 `[2,4]`、
输出没有塌回初始状态（`abs > 1e-6` 就算「动过」）、`state=None` 与全零状态等价、
四个参数张量都有梯度、`name()` 的字符串 —— **一条也没有读具体数值**。

这是「让被测符号消失的输入」这一族的第六个变体，但方向不同：前几个变体是
「某个输入让符号恒等」，这里不是输入的问题，是**断言根本没落到数值上**。
只要断言只问「动过没有 / 形状对不对 / 梯度有没有」，门切片挪到哪一片都能满足。

判据不写成 golden 数值（四个 target 浮点末位不敢保证一致），而写成**参考实现**：
从 `(cell : &Module).parameters()` 取四个张量，按文件头文档里的公式手写一遍
`z = σ(xz + hz)`、`r = σ(xr + hr)`、`n = tanh(xn + r * hn)`、`h' = (1 - z) * n + z * h`，
逐元素比。这是「对定义」而不是「对历史输出」：跨后端稳定，任何挪位立刻失配。

第二条用例直接钉「三个门是三条不同的切片」：`weight.shape = [3 * hidden, 3]` 是
`3 * hidden` 宽的投影，三条切片各自取 `hidden` 宽；`hidden = 4` 让 `2 * hidden` 与
`2 / hidden` 取到不同的数（8 与 0），并断言 z 片与 n 片**不是逐位相同**。

## 3. `ops/conv.mbt` 四个 survivor 的等价论证（本轮重新逐条判）

这四个不是新出现的，是早前一轮判过「不可达」的；本轮换 seed 重扫又浮上来，
于是把理由重写成可复核的论证，而不是留在「不可达」三个字上。

| 落点 | 变异 | 为什么改不动对外行为 |
|---|---|---|
| `:226` | `if s <= 0` → `<` | `s = if stride == 0 { kernel } else { stride }`，而 `kernel > 0` 已在 `:222` 拒掉，所以 `s == 0` **构造不出来**：`stride = 0` 映射到 `kernel`，`stride < 0` 落到 `< 0`。 |
| `:267` | `nan_acc = best - best` → `best + best` | 累加器的**有限值从不被读**，只被 `:284` 的 `nan_acc != nan_acc` 问「见过 NaN 吗」。`best = ±inf` 时 `inf - inf` 是 NaN、`inf + inf` 不是 —— 但两者的差别只在于**进不进冷路径**，而冷路径在没有 NaN 元素时扫完 `found = -1`、什么都不改。 |
| `:279` | `nan_acc + (v - v)` → `- (v - v)` | `v - v` 要么是 `+0`、要么是 NaN；加 0 与减 0 都恒等，加 NaN 与减 NaN 都传播。只问 NaN 性的累加器分不出来。 |
| `:305` | `if found >= 0` → `>` | `found` 取值为 `-1` 或某个合法下标；唯一差别在 `found == 0`，而那要求 NaN 落在**绝对下标 0**，也就是窗口自己的第一个元素（`first = (0*h + 0*s)*w + 0*s = 0`）。此时 `best` 初始化时就已经是 `xdata[0]`（NaN）、`best_idx` 已经是 `0`，跳过赋值得到的是同一对值。 |

四条都记 `equivalent`，`revisit_if` 写在 issue 里：`:267`/`:279` 的等价性依赖
「累加器只被问 NaN 性」，一旦有人开始读它的数值（例如「数这个窗口有几个 NaN」），
两个变异体立刻变成可区分的真缺陷。

## 4. 定向破坏

| 被改的行 | 改写 | rc | 点名的用例 | 结果 |
|---|---|---|---|---|
| `nn/rnn.mbt:89` | `2 * hidden` → `2 / hidden` | 2 | `gru_reference_sprint235_wbtest.mbt:22` | 1 红 / 196 |
| `nn/rnn.mbt:90` | 同上 | 2 | `…:22` | 1 红 / 196 |

还原后 `nn/rnn.mbt` 的 SHA256 与改前一致（脚本内断言 `restore True`）。

## 5. 复扫

`nn/rnn.mbt` 6 候选 **6 killed**。`ops/conv.mbt` 仍 87/91（四条等价），其余十五面全杀。

## 6. 计数

- `nn` 包 194 → **196**（+2）。
- 全仓 `moon test --target all`：见 CHANGELOG 与台账提交时的实测数字。
- 台账：round 175、设计过程 75 → 78 条、变异账本追加十七行。

## 7. 本轮新形状（写进 roadmap Phase 40）

1. **断言没落到数值上，是一种「符号消失」。** 形状对、变了、有梯度、能等价 ——
   这四条合起来仍然可以完全不知道前向算的是什么。判据要能回答「它算的是这个式子吗」，
   而参考实现（对定义）比 golden 数值（对历史）更稳、更容易复核。
2. **等价的理由要能重算。** 「不可达」是结论，不是论证；同一批 survivor 隔几轮会再浮上来，
   每次都该能一眼看出它为什么等价、以及什么改动会让它不再等价。
3. **守恒式的反面**：只问「动过没有」的断言，对**任何**保序、保形状、保可导的改动都成立，
   它测的是「没坏」，不是「对」。
