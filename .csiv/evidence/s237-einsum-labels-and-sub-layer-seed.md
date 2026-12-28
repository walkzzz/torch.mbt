# S237 / 0.1.390 证据：字母表的两端、零维标签、以及「闭式没被钉住」

日期：2026-12-28 · 任务：S237 · 版本：0.1.390 · 线：src

## 1. 变异扫描（`moon test --target native` 为杀死口径）

十五块此前未进过扫描的面，`--seed 2371`、`--max 400`、`--syntax-cmd "moon check --target native"`。

| 面对 | 文件 | 候选 | killed | survived | 状态 |
|---|---|---|---|---|---|
| 梯度的旗标 | `tensor/grad_flag.mbt` | 0 | — | — | **insufficient-data**（rc=3） |
| 后端契约 | `ir/backend.mbt` | 3 | 3 | 0 | ok |
| 图上的 einsum | `ir/einsum.mbt` | 23 | 20 | **3**（`:39` `:193` `:212`） | ok |
| 执行 | `ir/exec.mbt` | 10 | 10 | 0 | ok |
| 执行计划数据结构 | `ir/exec_plan.mbt` | 19 | 19 | 0 | ok |
| 算子词表 | `ir/op.mbt` | 0 | — | — | **insufficient-data** |
| 后端重定向 | `ir/retarget.mbt` | 0 | — | — | **insufficient-data** |
| 激活层壳 | `nn/activation.mbt` | 0 | — | — | **insufficient-data** |
| 检查点 | `nn/checkpoint.mbt` | 4 | 4 | 0 | ok |
| Dropout | `nn/dropout.mbt` | 5 | 4 | **1**（`:56`） | ok |
| 嵌入层 | `nn/embedding.mbt` | 2 | 2 | 0 | ok |
| 冻结 | `nn/freeze.mbt` | 1 | 1 | 0 | ok |
| 恒等 | `nn/identity.mbt` | 0 | — | — | **insufficient-data** |
| 模块基类 | `nn/module.mbt` | 1 | 1 | 0 | ok |
| 种子派生 | `nn/seed.mbt` | 3 | 2 | **1**（`:61`） | ok |

合计 71 候选，五个 survivor。零候选的五面按 `insufficient-data`（rc=3）记，
不记 MS 1.0 —— 没有变异对象时 MS 不可测。

## 2. 真缺口一：字母表的两端（`ir/einsum.mbt:39`）

```text
(code >= 65 && code <= 90) || (code >= 97 && code <= 122)
```

`>=` 改成 `>` 之后 `'A'`（65）从「字母」变成「非字母」。既有用例
（`ir/einsum_refusals_sprint186_wbtest.mbt`）的 spec 全用小写、且字母都在中间
（`i` `j` `k`），四个端点（`A` `Z` `a` `z`）一个都没出现过。

新增 `ir/einsum_labels_sprint237_wbtest.mbt`：`"AZ,ZA->AZ"` 与 `"az,za->az"` 各做
`einsum_attrs` → `einsum_spec` 往返 + `einsum_infer_shape`；并以 `"a_,_a->a"` 作对照，
确认真正的非字母仍被拒（否则「什么都收」也能满足）。

## 3. 真缺口二：维度为 0 的标签（`ir/einsum.mbt:193` `:212`）

```text
:193  if dims[code] >= 0                     // 第一个操作数里这个标签绑过没有
:212  if seen >= 0 && label_in(b_labels, code, j)
```

`dims` 的初值是 `-1`（未绑定哨兵），而一个**尺寸为 0** 的标签写进去就是 `0`。
`>= 0` 改成 `> 0` 之后，`0` 被判成「没绑过」：同一个操作数里重复的标签不再算对角形，
被静默接受。这是同一个「**边界不是越界，是那一格**」的第七次出现，但这一格的形状更细：

> 哨兵值是 `-1`，合法值域从 `0` 起步 —— 于是 `>= 0` 与 `> 0` 之间隔着**一个合法值**，
> 不是隔着越界。

用例（同一文件）：`"ii,j->j"` 配 `[0,0]`（`:193` 那格）、`"ij,jj->i"` 配 `[2,0]`/`[0,0]`
（`:212` 那格，`seen == 0`），两条都要求对角形被拒；再给一条对照
`"ij,jk->ik"` 配 `[2,0]`/`[0,3] -> [2,3]`，确认零维的**合法**收缩不被连坐。

## 4. 真缺口三：子层种子是闭式，而既有用例只问关系（`nn/seed.mbt:61`）

```text
((anchor + offset) % 2147483647L).to_int()
```

`+` 改成 `-` 之后存活。既有用例问的是「两个默认实例权重不同」「显式 seed 可复现」
「`Int32::max` 不回绕成负数」—— 一个减法同样满足这三条：各子层照样不同、照样复现、
照样非负，只是每个子层换了一条权重流。

这是「断言没落到数值上」的另一面：**关系对了，式错了**。判据只能是闭式 ——
给出 `(anchor, offset)` 就给出唯一的 Int32。新增 `nn/sub_layer_seed_sprint237_wbtest.mbt`：
`(10,5) -> 15`、`(0,0) -> 0`、`(2147483640,10) -> 3`（Int64 里加的意义）、
`(2147483647,1) -> 1`、`(2147483647,0) -> 0`，再加一个区间扫描断言
`0 <= s < 2147483647`（不落进 `-1` 哨兵、不撞取模数）。

## 5. 判等价的一个（带 `revisit_if`）

`nn/dropout.mbt:56`：`self.rng.double(min=0.0, max=1.0) >= self.p`，`>=` → `>`。

两式只在 **`rand == p` 恰好相等**时分叉：`>=` 保留并缩放 `1/(1-p)`，`>` 丢弃。
构造不出这个格：

- `p` 被构造器限在 `[0, 1)`（`:27` 正向写法，`NaN` 也进不来），`p = 0.0` 走早退（`:51`）；
- 流是 `Rand::chacha8`，`double()` 的取值是 53 位格点上的均匀值，`p` 是某一个具体格点的
  概率是 `2^-53`；RNG 既不可定位也不能查表，没有「取到恰好 `p`」的入口；
- 把 `p` 设成必然命中的值（1.0）已被构造器拒绝。

因此这不是「边界没测到」，而是**可观测差异只存在于一个测度为零的事件上**。
`revisit_if`：RNG 换成可注入的固定序列（测试用 mask 表），或 `Dropout` 接受显式 mask，
或 `p` 的上界放宽到含 1.0 —— 任何一条成立，这个格立刻可构造。

## 6. 定向破坏与复扫

| 行 | 变异 | 结果 | 点名 |
|---|---|---|---|
| `ir/einsum.mbt:39` | `code >= 65` → `code > 65` | killed | `ir/einsum_labels_sprint237_wbtest.mbt:35`（`InvalidArgument`） |
| `ir/einsum.mbt:193` | `dims[code] >= 0` → `> 0` | killed | 同文件 `:58`（`"no error" != 对角形拒绝`） |
| `ir/einsum.mbt:212` | `seen >= 0` → `> 0` | killed | 同文件 `:63`（同上） |
| `nn/seed.mbt:61` | `anchor + offset` → `anchor - offset` | killed | `nn/sub_layer_seed_sprint237_wbtest.mbt:22`（`5 != 15`） |

四处 `finally` 还原后 SHA256 与改前一致（`des237.json` 的 `sha_ok` 全为 `true`）。
同轮同口径复扫：`ir/einsum.mbt` **23/23**、`nn/seed.mbt` **3/3**、
`nn/dropout.mbt` 4/5（唯一 survivor 即 `:56`，等价）。
