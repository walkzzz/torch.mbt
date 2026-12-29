# S252 / 0.1.406 — 采样（温度 / top-k / top-p）

## 缺口

G10 的三条（decoder 层 / 增量解码 / GQA）在 0.1.405 收口，但「能前向」不等于「能生成」：
生成要按概率抽下一个 token，而清单里这一条一直写着「未开始」。拦路的是两个缺失的原语：
没有 `multinomial`，也没有 `cumsum`——按累积概率抽一次在 `[B, 32k]` 上是 O(V²)。

## 换了等价表述，而不是加原语

Gumbel-max：`argmax(logits_i / T + g_i)`，`g_i = -log(-log(u_i))`，`u_i ~ U(0,1)`。
与「softmax 后按累积概率抽一次」分布相同，但只需要 `exp` / `log` / 逐元素加法 / argmax。
**先问「换个等价形式还需要这个原语吗」，再问「要不要加原语」。**

## 判据

| 判据 | 用例 | 被它杀掉的错法 |
|---|---|---|
| `top_k_mask` 只留 k 个、其余 `-inf` | `keeps exactly k when there are no ties` | 阈值取到最小端（排序没反转）、用有限哨兵 |
| 并列值按 `>=` 第 k 大保留 | `keeps ties at the cut` | 用 `<=` 砍掉并列项 |
| 逐行、可换轴 | `works per row on a 2-D batch` | 所有行共用同一 base |
| `top_p` 保留跨阈值的那个 token | `keeps the token that crosses p...` | 用 `keep = j` 把它一起砍掉 |
| `top_p` 至少留一个 | `keeps at least one token` | 空行（下游表现为「生成空白」） |
| `top_k = 1` → argmax | `top_k = 1 makes the draw deterministic` | 掩码根本没接上 |
| `T` 生效 | `temperature below 1 concentrates on the argmax` | 温度被忽略 |
| 分布频率 | `the frequencies are roughly the probabilities` | 均匀抽、贪心抽、噪声公式写错 |
| 支撑集 | `the sampled ids stay inside the mask` | 掩码之外的 token 被抽到 |
| 可复现 | `the same explicit seed gives the same ids...` | 种子没进到噪声 |
| 拿掉任何一项都不崩的错值 | `greedy takes the first maximum` | `>=` 让最后一个最大值赢 |

## 定向破坏：9 处，7 杀，2 处证为**等价**

| # | 破坏 | 结果 |
|---|---|---|
| M1 | 排序后不反转（阈值是第 k 小） | killed |
| M2 | 并列项用 `<=` 砍掉 | killed |
| M3 | 跨阈值的 token 一起砍 | killed |
| M4 | `keep` 初值 0 而非 1 | **等价**（见下） |
| M5 | 忽略 `temperature` | killed |
| M6 | `top_k` 条件分支空转 | killed |
| M7 | Gumbel 噪声符号取反 | **等价**（见下） |
| M8 | 所有行共用第 0 行的 base | killed |
| M9 | 贪心用 `>=`（最后一个最大值赢） | killed |

**M4 为什么等价。** 初值 0 只在 `total` 不是正数时被读到，也就是整行都是 `-inf`
（`exp(-inf - -inf)` 是 `NaN`）。那种行两种取值都以同一条 `row 0 has none` 收场：
`keep = 1` 留下的是本来就 `-inf` 的 argmax 槽，`sample_ids` 仍视其为被屏蔽。
可达状态里没有能分开两者的输入——**这是等价变异，不是漏网**。

**M7 为什么等价。** 比较 `l_i - G_i` 与 `l_j - G_j` 等价于比较 `l_i - l_j` 与
`G_i - G_j`。两个独立 Gumbel 的差是 **Logistic(0,1)**，分布对称，于是
`P(G_i - G_j < l_i - l_j) = sigmoid(l_i - l_j) = softmax_i`——与正确符号给出同一个分布。
任何只测分布的用例都杀不掉它；这不是判据太弱，是变异真的不改变语义。

## 测试自身的坑：不要碰进程级共享状态

第一版用例用 `manual_seed` + 末尾 `set_seed_state` 还原。**还原不成立**：
`seed_state()` 只返回 `(base, offset)`，分不出「从没种过」与「种了 0」，而两者是不同的流
（`new_rand` 的 `seeded=false` 分支是固定一条 `chacha8()`）。于是同进程里后跑的
`dropout_wbtest.mbt` 的 keep-rate 带当场变红。

第二版改成显式 `seed`（`new_rand` 的 `seed >= 0` 分支不碰那个槽）。仍未全绿：一个用例
在掩码校验**之前**就 raise 了，但它已经先抽了一次噪声，把未种子流往前挪了一格。给每个
用例都补上显式 seed 后全绿。**共享状态要么隔离，要么别碰；「先改再还原」在状态不可读时
不是隔离。**

## 退出

`nn` 225 → 239；全仓 1554 → 1568；`moon check --deny-warn` 无告警；门禁 37/37。
