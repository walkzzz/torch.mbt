# S241 / 0.1.395：非标量 `backward()` 拒绝静默播种 `ones`，新增 `backward_with(seed)`

## 目标（可判定的那一句）

对一个 `numel != 1` 的输出调用 `backward()`，**必须报错并且消息指名形状**；要算这个输出的 VJP，
必须显式给种子，且**换种子必须换结果**。不是"文档里写清楚"，是行为上不能再给出错梯度。

## 缺陷本身

`backward()` 原先无条件把上游梯度播成 `ones`，等价于对 `sum(y)` 求导。`mul(x, x).backward()`
因此不报错，给出的是 `d(sum(x²))/dx` —— 训练照跑、loss 照降、梯度是**另一个函数**的梯度。
PyTorch 在同样位置直接报错。这类缺陷比缺功能坏：缺功能当场失败，错梯度要到对拍或 loss 卡住才暴露。

## 判据强度：为什么 `zeros` 那条是必须的

三条断言里，只有第一条（拒绝）和第三条（形状不符）是不够的：把 `backward_with` 写成
`ignore(seed); 播 ones`，两条仍然绿 —— 拒绝分支根本走不到 seed，形状分支只看 shape。
`ones` 与 `zeros` 必须给出**不同**的梯度，才证明 seed 真的被读了、而不是回退到原来的 ones。

## 实测

| 项 | 结果 |
| --- | --- |
| `moon check --deny-warn --target native` | 通过 |
| `moon test --target native -p tensor` | 126/126 |
| 全仓 `moon test --target native` | 1438/1438 |
| `scripts/quality_gate.ps1`（42 步，bump 前） | **42/42 ALL GATES PASSED** |
| 门禁首轮 | 41/42，唯一失败项 = `node scripts/check_errors.mjs`（两条新消息未登记 `docs/errors.md`） |

## 破坏点（把实现改坏，测试必须红）

- 删掉 `backward_seed` 里的 `numel != 1` 守卫 → 第一条断言红（`[2]` 上 `backward()` 不再抛）。
- 让 `backward_with` 忽略 seed 回退 ones → 第二条红（`zeros` 得 `[0,0]` 变成 `[2,4]`）。
- 去掉 seed 的形状/元素数检查 → 第三条红（`ShapeMismatch` 不再出现）。

## 登记 `docs/errors.md` 的两次弯（值得记住）

1. 第一版把完整例句 `backward seed of shape [3] does not fit output of shape [2]` 写进表：
   正向（文档 → 源码逐字）过，反向（源码 → 文档）红 —— 源码里是插值模板。
2. 第二版把占位符写成 `{s}` / `{y}`：仍红。**这一侧不是按静态前缀匹配，是整串 `includes`**。
   最终把「消息」列填成源码里逐字存在的最短片段（`backward seed of shape`），完整文案放进
   「触发条件」列的叙述里 —— 门禁只要求**这一行**同时含锚点与源文件路径。

## 未做的事（诚实边界）

- **没有**做 seed 广播：形状不符就拒。广播后的 VJP 等于悄悄换了求和权重，和原来那条隐式 ones 同病。
- **没有**提供 `backward_loss` 这类快捷入口：任何"替你选损失函数"的缺省都是同一类错误。
- **没有**改 `no_grad` / 图遍历本身：`backward_impl` 只是把种子参数透传，语义未动。
