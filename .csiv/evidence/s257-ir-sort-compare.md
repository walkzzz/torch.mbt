# S257 · 0.1.411 — 排序的两半与唯一的比较（G12 第三切片）

日期：2026-12-29　线：src　风险档位：M　任务号：S257

## 这一版要解决的问题

`ops.sort` / `ops.argsort` / `ops.equal_mask` 三个内核早已存在于 `ops`，但 `ir.OpKind`
里一个都没有：下游解码器的 top-k、采样前的掩码统计、以及「按分数重排后再取前 k」这类
步骤，在图里写不出来，只能退回 eager。G12 的缺口从 51 对 62 收窄到 54 对 62。

## 决策一：一个节点只有一个输出槽，排序被拆成两个算子

`ops.sort` 一次给 `SortResult { values, indices }`。图节点只有一个输出槽——`infer_shapes`
按「每个值槽一个形状」建数组，`serialize` 也为每个节点写一个输出。给节点加第二个输出
要动这三处的前提，收益只是少一个节点，不划算。所以 `Sort` 取 `values`、`Argsort` 取
`indices`，属性同构（轴 attr 0 默认 `-1`，`descending` attr 1 的 `0`/非 `0`）。

- 弃案：给 `Graph` 节点加第二输出槽。理由：`values` 在多处是「一节点一槽」，
  改它是结构性变更，与「补齐词汇表」这一版的目标不成比例。
- 弃案：只加 `Sort`，`argsort` 让调用方自己 `narrow` + 索引。理由：那需要在图里再做
  一次 gather，等于把 eager 已经算好的下标丢掉重算。

## 决策二：`sort` / `argsort` 不声明进 wasm 子集

排除表从 7 变 9，声明数 45/54。理由：子集的含义是「有低级化实现」，一趟沿轴的稳定比较
扫描既不是逐元素也不是收缩核，声明进来会让下游在 wasm 上拿到一份能跑却算错的降级程序。
这一版宁可让计数变难看（7 → 9），也不让 `swap-region` 之外那类「看起来也能声明」的算子
混进子集。排除理由与窗口算子同构：缺的是同一个 kernel 家族，共用一句。

## 决策三：`equal_mask` 保持 F32，不顺手改成 BOOL

`tril_mask` / `causal_mask` 是 BOOL，`equal_mask` 是 F32——S27 的重量级测试
（`mask_dtype_wbtest.mbt:47`）明确记录「`equal_mask` 产出的 F32 掩码被接受且会广播」。
图侧若按「掩码应该是 BOOL」的类型直觉去改，会把下游已经在用的 dtype 换掉。这一版只接线，
不改语义。

## 定向破坏（10 处，脚本 `break411.py` / `m9m10.py`）

| 变异 | 结果 | 说明 |
|---|---|---|
| M1 `sort` 的轴读 attr 1 | 杀 | `dim=0` 用例红（每列都会变的输入） |
| M2 `descending` 判据取反 | 杀 | 倒序期望值红 |
| M3 删掉 `dim_of` 校验 | 杀 | 两条轴越界拒绝红 |
| M4 `EqualMask` 形状取 `inputs[0]` | 杀 | `[2,1]×[1,3]` 用例红 |
| M5 `EqualMask` arity 2 → 1 | 编译期拒 | 匹配臂删掉后 `arity` 不再穷举（[0011]），不是运行期断言杀 |
| M6 `Sort` 拼写改成 `sort_asc` | 杀（2 条） | 写读往返 + 词表计数 |
| M7 `parse("argsort") => Sort` | 杀 | 往返后算子变了 |
| M8 删掉 sort/argsort 的排除理由 | 杀（3 条） | 计数 45/54、排除 9、理由 6 |
| M9 两个算子的 `what` 串互换 | **初版存活 → 补断言后杀** | `dimension N out of range` 不带算子名，只有小数轴（`1.5`）才带 |
| M10 `EqualMask` 从 `is_elementwise` 摘掉 | **初版存活 → 补断言后杀** | 逐元素标记只影响分段，不改变任何数值 |

两处存活是这一版真正的收获：它们说明「形状全对 + 数值全对」仍有两处无人钉住的地方。
补的两条断言（`sort dim must be an integer, got 1.5` / `argsort dim must be an integer,
got 0.5`、以及 `is_elementwise` 的三个布尔）就是为它们写的，之后 M9 / M10 各自转红。

## 数字

- `OpKind` 51 → 54；`to_str` / `parse` / `arity` / `is_elementwise` / `is_compute_heavy` 五投影同步。
- wasm 声明 44 → 45，排除 7 → 9，理由 5 → 6 条。
- `ir` 224 → 225；全仓 1586 → 1587。
- 门禁 37/37（声明后一次、used 行后一次）。
- CI `52498307313` success（8 个 job 全绿）；Release `52498307706`：Verify / GitHub Release /
  Publish 三个 job success，Install job 在收尾时仍队列中。
- 注册表 `0.1.411`，`build_status=success`。

## 留给下一版

G12 还剩 8 个：`masked_select`（输出长度在图上是动态的，需要「形状依赖数据」这条规则的
第一次落地）、比较族的 `less` / `greater`（`ops` 侧只有 `equal_mask`，其余要新写内核）、
`sin` / `cos`（`ops` 连内核都没有）。下一个切片应当先做 `masked_select`：它是唯一需要
新规则的一个，越晚做越贵。
