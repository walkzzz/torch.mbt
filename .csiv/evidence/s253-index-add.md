# S253 / 0.1.407 — 行散射 + 因果掩码（下游 ①②③ 的一部分）

## 缺口

下游 `moonmind` 的缺口清单（`moonmind-开发进展与上游缺口-0.1.405.md`）里，阻塞最硬
的两条都不在 `nn`，而在 `ops`：

1. **MoE 只能是「E 个专家全算 + 权重置零」。** 已有的 `scatter_add` 是**逐元素末轴**
   下标、且要求 `src` 与 `t` 同形状。下游原样报错：
   `scatter_add([2,3], idx=[0,1], src=[2,3])` → `scatter_add needs 6 indices, got 2`。
   数值等价，代价 E 倍——正好是 MoE 存在的理由。
2. **每个 LLM 都要手搓 `[T,S]` 掩码。** 增量解码时 `T != S`，手上没有一张现成的
   `[T,S]` 张量可依。

## 名字只差一个词，语义差一整条轴

`scatter_add` 与 `index_add` 在 PyTorch 里是兄弟，在本仓里是两件事：
`scatter_add` 的 `index` 与 `src` 同形、逐元素指到末轴；`index_add` 的 `index` 是一维、
每项指一整块。**缺口清单给的是下游报错原文，不是「缺 scatter」这种概括**——按原文复现
一次，结论才落在「哪一轴的哪一条约定」上。

实现走 `(outer, block, inner)` 三段偏移：`outer` = `dim` 左边各轴之积、`inner` =
右边各轴之积（不假设末轴连续）。`gather` 的反向也是这么写的，两处共用同一形状的偏移
重建，免得上下两半各漂一次。

## 判据

| 判据 | 用例 | 被它杀掉的错法 |
|---|---|---|
| 重复下标**累加** | `accumulates repeated rows instead of overwriting` | 赋值代替累加 |
| 左操作数不被改写 | 同上（`t.data[0]` 仍为 0） | 直接在 `t.data` 上累加 |
| 按行搬 2-D 源 | `scatters rows of a 2-D source along axis 0` | 只搬一个元素 |
| 中间轴 | `works along a middle axis`（`[2,3,2]`, `dim=1`） | 硬编码末轴 |
| 负下标 | `resolves negative indices the way Python does` | 一律拒 / 反复算错 |
| 越界消息引用原值 | 同上（`index -4 ... of size 3`） | 报解析后的 3 |
| 反向两条腿 | `carries gradients to both operands` | `d_t` 丢失（只查 `src` 不会红） |
| 块数校验 | `refuses a source block count that disagrees with the index` | `index` 与 `src` 错位静默丢贡献 |
| 三角逐格 | `tril_mask marks the lower triangle in BOOL` | `diagonal` 忽略、批维串块 |
| 因果 `T != S` | `causal_mask handles T != S and a left offset` | `offset` 忽略、边界 `<` |
| 两入口几何一致 | 同上（方阵与 `tril_mask` 逐格相等） | 两套三角约定 |
| 直接对接掩码消费方 | `causal_mask composes with select on a BOOL mask` | 返回数值型掩码 |

## 定向破坏：10 处，10 杀

| # | 破坏 | 结果 |
|---|---|---|
| M1 | 赋值代替累加 | killed（2 红） |
| M2 | `axis` 硬编码成 `rank - 1` | killed（3 红） |
| M3 | `acc_grad(t, …)` 换成 `ignore` | killed（1 红） |
| M4 | 负下标一律归 0 | killed（1 红） |
| M5 | 块数校验短路 | killed |
| M6 | `tril_mask` 忽略 `diagonal` | killed |
| M7 | `causal_mask` 忽略 `offset` | killed |
| M8 | `causal_mask` 边界 `<=` 改 `<` | killed |
| M9 | `tril_mask` 批维全用第 0 块下标 | killed |
| M10 | 直接在 `t.data` 上累加（写穿操作数） | killed |

**M4 的第一次分类是 `COMPILE-ERROR`，不是「杀掉」。** 初版破坏写成
`if r < 0 { ignore(size) }`，而 `size` 仍被随后的范围检查用着——编译器先红，测试根本没
跑。改成「负下标一律归 0」（语义上也是一个真实的错法）后才得到 1 条红。**编译失败不算
负向证明**：它证明的是这段代码不合法，不是判据抓到了错。

**M3 的第一次是 `PATCH-MISS`。** `moon fmt` 把 `@tensor.acc_grad(t, g.copy())` 的缩进
改过，破坏脚本按原文替换当然落空——落空的补丁必须与「活下来」分开记，否则一次成功的
破坏会被读成一处漏洞。

## 数字

- `ops`：324 → 332 用例；全仓 1568 → 1577。
- 37 项门禁：`37 / 37`（首轮 35/37：`check_errors` 缺 8 条消息登记且漏了源文件列，
  `check_roadmap_versions` 顶部版本号未跟；补完各自绿）。
- 已发布 `0.1.407`，tag `v0.1.407`，`--atomic` 推送。

## 留给下一版

- 下游 ②：rank>2 `matmul` / `linear`（批量吞吐，实测等长批 4 只 1.30×）。
- 下游 ④：`from_data_unchecked`（不再 raise 污染签名）、`from_data` 默认 dtype。
- `triu` 与 `tril_mask` 的数值形式若下游要，按「保留上/下三角、其余置零」另开，
  不改这两个的返回类型。
