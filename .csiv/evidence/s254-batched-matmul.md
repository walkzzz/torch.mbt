# S254 / 0.1.408 — 批维矩阵乘 + 免校验构造（下游 ②④ 的一部分）

## 缺口

缺口清单（`moonmind-开发进展与上游缺口-0.1.405.md`）第 ② 条给的是下游的实测报错：

```text
ops.matmul([2,2,2],[2,2])      -> matmul expects rank-2 tensors
nn.Linear                       -> 内部 reshape 到 2 维，走同一个内核
等长批 4 的吞吐                  -> 仅 1.30×（ragged 1.18×）
```

这条数字容易被读成「内核慢」。不是：1.30× 是**调用方自己写循环**得到的——每批一次 `Array`
分配、一次切片拷贝、一次反传拼接。2-D 内核看不见这笔开销，因为它在调用方那边。

第 ④ 条：`from_data` 会 raise，于是「读一段刚切好的、长度已知的权重」也要把 `raise
TorchError` 染到整条调用链上。

## 做了什么

**批维进内核。** 末两轴收缩，左边全部是批；右边 rank-2 时按批复用（`x @ W`）。批维按**积**
比对而不是逐轴：`[2,3,M,K]` 与 `[6,K,N]` 在广播意义下对得上，逐轴比会把合法的形状拒掉。

`transpose2d` / `matmul_kernel` 都改成带偏移的 `_into` 形式，外层零偏移的包装保留——这样一批
的转置落在同一块 scratch 上，不需要为每批分配。**这是「循环搬到库内」的实际含义：省掉的是
分配与拷贝，不是把 2-D 内核变快。**

**反向逐批 + 广播求和。** 批内的 `dA`/`dB` 各归各批；rank-2 的 `W` 只有一份 `dW`，必须是各批
之和。

## 判据

| 判据 | 用例 | 被它杀掉的错法 |
|---|---|---|
| 逐批等于 2-D 结果 | `batched matmul matches the per-slice 2-D result` | 批间串用步长（形状仍然对） |
| 第 2 批用第 2 批的数据 | `a rank-2 operand is one matrix reused by every batch` | 复用第 0 批的 `a` 块 |
| 反向闭式 `dA`/`dB` | `batched matmul carries gradients to both operands` | 漏乘、错步长、只写一批 |
| 广播权重梯度求和 | `a broadcast weight sums its gradient over the batch` | 只留最后一批的贡献 |
| `linear` 接高维 | `ops.linear accepts a rank-3 input` | 只支持 2-D 输入 |
| rank<2 与批维不等 | `matmul refuses rank<2 and mismatched batches` | 越界读 / 静默少算批 |
| `from_data_unchecked` 同值同截断 | `from_data_unchecked builds the same tensor without raising` | 跳过 `dtype` 截断、静默补零冒充校验 |

## 定向破坏：8 处，8 杀

| # | 破坏 | 结果 |
|---|---|---|
| M1 | 前向每批都用第 0 批的 `a` 块 | killed（3 红） |
| M2 | 前向每批都用第 0 批的 `b` 块 | killed（1 红） |
| M3 | `dW` 写成赋值而非累加 | killed（1 红） |
| M4 | 批维不一致的判据短路 | killed（1 红） |
| M5 | rank 判据整条移除 | killed（3 红） |
| M6 | `out_shape` 丢掉批维 | killed（5 红） |
| M7 | `from_data_unchecked` 跳过 `dtype` 截断 | killed（6 红） |
| M8 | 反向每批都用第 0 批的 `a` 块 | killed（3 红） |

**M3 与开发期是同一条错。** 前向里 rank-2 的 `W` 被每一批复用，反向写进同一段缓冲区 →
`dW` 只剩最后一批。开发期它先红了一次（`12 != 16`），因为判据写的是闭式值
（`dW[k][j] = Σ_{b,i} A[b][i][k]`）而不是「梯度非空」。破坏脚本重放同一条，仍是 1 红。

**开发期的三次手算错都在期望值上。** `[[1,2],[3,4]] @ [[1,0,2],[0,1,1]]` 我写成了
`[[2,2,4],[4,4,10]]`（正确是 `[[1,2,4],[3,4,10]]`）；`dA` 的行和算错一列；`linear` 的
`out[6]` 我按第 0 行算。三处都是**期望值错**，被 `moon test` 直接顶回来——错在期望值上比错在
实现上便宜，因为后者要靠破坏才知道。

实现里的真错三处，全部是被判据逼出来的：

1. `dA` 用了转置后的 `bt` 且把行步长写成收缩长度（应该直接用 `bd`，行步长 = `n`）；
2. 广播权重 `dW` 未累加；
3. `out_shape` 丢批维（被 M6 复现）。

## 数字

- `ops`：332 → 339 用例；全仓 1577 → 1584。
- 37 项门禁：`37 / 37`（本轮一次通过，`check_errors` 两条新消息已按「锚点 + 源文件」登记）。
- 契约变更（不兼容）：`matmul` 对 rank>3/3 不再报错；旧用例
  `bce_matmul_guard_sprint57` 里「rank-3 被拒」改成「rank-1 被拒」，消息由
  `matmul expects rank-2 tensors` 变为 `matmul needs at least rank 2, got {ar} and {br}`。
- 已发布 `0.1.408`，tag `v0.1.408`，`--atomic` 推送。

## 留给下一版

- 下游 ④ 的另一半：`from_data` 的默认 `dtype` 仍是 `F32`（下游想默认 `F64` 把对拍阈值压到
  `1e-12`）。这是**不兼容的默认值变更**，会改掉每一张常量表的存储精度，本版没做；需要下游
  先确认可以按显式 `dtype=` 迁移。
- G12（`OpKind` 40 < ops 62）：新增的算子还没有 IR 表示。
