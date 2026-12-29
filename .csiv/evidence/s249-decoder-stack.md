# S249 / 0.1.403 — decoder 三件套（G10 前半）

- 任务：`S249`，风险档位 `M`，线 `src`，版本 `0.1.403`
- 外部输入：`D:\forPycharm\mtorch-缺口总清单-0.1.397.md` §G10（行 140–143）
- 结论一句话：`RMSNorm` / `RoPE` 从「必须手写」变成库件；`MultiheadAttention` 的
  「`batch = 2` 直接报错」被撤掉，换成任意 `B` + `mask?` + `causal?`。全仓 1532 → 1543。

## 1. 缺口原文与落地

| G10 原文 | 0.1.403 之后 |
|---|---|
| `nn` 无 `RMSNorm`，Llama/Qwen 系要手写 | `nn.RMSNorm{dim, eps, weight}` + `Module` 实现 |
| 无 `RoPE`，位置编码要手写 | `nn.rope_theta` / `rope_table` / `apply_rope`（带 `offset`） |
| `MultiheadAttention` 只吃 `[1, T, D]`，`batch = 2` 报错 | `apply(x, mask?, causal?)`，任意 `B` |
| 无 GQA / KV cache | **未做**，留给 S250；`offset` 已是 KV cache 需要的那一块 |

## 2. 三个判据，以及它们各自会漏掉什么

写测试时先问「哪个错实现能通过这条断言」，答案决定断言写在哪：

| 件 | 会漏掉的错实现 | 因此钉住的判据 |
|---|---|---|
| `RMSNorm` | 先减均值再除 RMS（即 `LayerNorm` 少个 bias）。随机输入下两者数值接近 | **常值行**：`LayerNorm` 给 0，`RMSNorm` 给 1 |
| `RMSNorm` 反向 | 只写前向、梯度靠 `ones` | 输入梯度对拍有限差分（`1.0e-3`）；权重梯度 = 归一化后的输入（`1.0e-6`） |
| `RoPE` | 相邻槽成对（GPT-J 约定）或「前后半各转一次」。**两者都保持每个向量的范数** | **相对位置**：`dot(rope(q,3), rope(k,7)) == dot(rope(q,0), rope(k,4))`；同距平移不变；距离 0 退化为原点积 |
| `RoPE` 表 | `offset` 只是摆设（`pos = t`） | `rope_table(1, d, offset=3)` 与 `rope_table(4, d)` 第 3 行逐位相等（`1.0e-12`） |
| MHA 批量 | reshape 把数据错开，形状对、数值错 | `B = 2` 与两次 `B = 1` **逐位**相等（`1.0e-6`） |
| MHA 因果 | 收了 `causal` 但没传下去 | 改最后一个 token，前三个输出**不许动**；非因果时三个全动 |
| MHA 掩码 | 掩码收了但没传下去 | `BOOL` 掩码只留 key 0 时三行输出相同 |

## 3. 实现里踩到的两个真问题（都是测试逼出来的）

1. **`rotate_half` 把「轴号」当成「宽度」用了一半**。第一版写的是 `let half = dim / 2`，
   而 `dim` 是轴下标（`rank - 1`）。宽度 4 的轴于是切出 `[.., 2]`，`concat` 之后仍是
   `[.., 2]`，形状错误在下一层 `mul` 才炸。**范数测试当场抓到了它**——如果不是先写了
   「范数保持」，这个错误会以「相对位置不对」的形式出现，排查方向会被带到角度上。
   修法：`let half = x.shape[dim] / 2`。
2. **`nn` 不能直接用 `@numerics`**。`cos_turns` / `sin_turns` 在 `numerics` 包里，`nn`
   刻意不依赖它（那是热路径标量核，不是层代码）。改用 `@math.sin/cos`（弧度），
   代价是表用 libm 算——每序列一次，不是每 token 一次。

## 4. 定向破坏（8 处，8 杀）

脚本 `break403.py` / `break403b.py` / `break403c.py`，每处改一处决策，再看新用例死不死。

| # | 破坏 | 结果 | 打死的用例 |
|---|---|---|---|
| D1 | `RMSNorm` 忘了乘 `weight` | 杀 1 | 权重缩放 + 梯度 |
| D2 | `RMSNorm` 减掉均值（退化成 LayerNorm） | 杀 3 | 方向、常值行、梯度 |
| D3 | `RoPE` 改成相邻槽成对 | 杀 2 | 范数、相对位置 |
| D4 | `rotate_half` 第二半不取负 | 杀 2 | 范数、相对位置 |
| D5 | 注意力丢掉 `causal` | 杀 1 | 因果遮蔽 |
| D6 | 注意力丢掉 `mask` | 杀 1 | 掩码只留 key 0 |
| D7 | 头维重排成 `[B, T, H, Dh]` | 杀 8 | 批量 + 3 个老 MHA/Transformer 用例 |
| D8 | `RoPE` 表忽略 `offset` | 杀 1 | offset 与长表行一致 |

**两处「0 杀」都不是漏洞，而是发布前先修掉的两个坑**，记账方式与 0.1.402 的 D3 一致：

- 首轮 D4 / D5 / D6 报 **PATCH-MISS**：`moon fmt` 把 `dim=dim`、`mask?=mask, causal=causal`
  改写成 `dim~`、`mask?, causal~`，脚本里的 `old` 串不再存在。这是「破坏没落地」，
  不是「破坏落地了但没测出来」——两者必须分开记账，否则会误判测试太松。
- 第二轮 D6 又失败在**编译**（`mask=None` 在这里不是清空可选参的写法），
  改成直接不传 `mask` 才真正跑起来。**编译失败不算杀**：它证明不了断言能抓住错数值。

## 5. 契约变更：两条老测试被反转，不是被删

| 老断言 | 0.1.403 |
|---|---|
| `layer.apply(ones([2,3,4]))` 抛 `InvalidArgument` | 接受，形状 `[2,3,4]`；改为拒绝最后一维错（`[2,3,6]`） |
| 文案 `expects a [1, T, D] input` | 文案 `expects a [B, T, D] input`；仍拒绝 rank ≠ 3 |

理由：拒绝的从来不是「多个样本」，而是「`[T, D]` 分不清 `T` 是批次还是序列」。
把「只支持单样本」当契约写进文案，读的人会以为这是设计，而不是未实现。

## 6. 复现

```powershell
cd D:\forMoonbit\torch.mbt
moon test                                       # 1543 / 1543
moon check --deny-warn
pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly   # 37 / 37
moon test -p walkzzz/torch/nn                   # 214 / 214
```
