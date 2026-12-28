# S230 — 边界不是「越界」，是那一格

日期：2026-12-28 · 版本：0.1.383 · 扫描工具：`scripts/变异.py`（skill 1.50.0）

## 1. 十三块扫描

| 文件 | candidates | killed | survived | 备注 |
|---|---|---|---|---|
| `optim/state.mbt` | 12 | 12 | 0 | 468 行但变异射程内只有 12 个算符落点（多数正文是文档字段拼接） |
| `tensor/autograd.mbt` | 7 | 6 | 1（`:166`，等价） | |
| `tensor/compare.mbt` | 9 | 9 | 0 | |
| `ops/take_rows.mbt` | 9 | 9 | 0 | |
| `ir/exec.mbt` | 10 | 10 | 0 | |
| `ops/pad.mbt` | 17 | 17 | 0 | |
| `ops/select.mbt` | 5 | 5 | 0 | |
| `ops/embed.mbt` | 6 | 6 | 0 | |
| `ops/util.mbt` | 11 | 11 | 0 | |
| `ir/planner.mbt` | 26 | 23 | 1（`:148`，等价）+ 2 无效 | |
| `ir/exec_plan.mbt` | 19 | 19 | 0 | |
| `ir/graph.mbt` | 12 | 7 → **10** | 3（`:51`、`:80`、`:112`）→ 0 | 另 2 个无效 |
| `ir/op.mbt` | 0 | — | — | `insufficient-data`：纯枚举与名字表，射程内无算符 |

合计 143 个候选，其中 4 个是无效变异体（语法不成立），有效 139 个，修后 139/139。

## 2. 三个真 survivor：三条上界守卫的「那一格」

`ir/graph.mbt`：

```text
:51   if offset < 0 || offset >= self.nodes.length()   "graph node {id} does not exist"
:80   if idx < 0 || idx >= limit                       "node input {idx} is not yet defined"
:112  if idx < 0 || idx >= limit                       "graph output {idx} is not defined"
```

三处 `>=` → `>` 同时存活。既有用例压到的是：

| 用例 | 喂的 id | 相对 `limit` |
|---|---|---|
| `ir/graph_refusals_sprint182_wbtest.mbt:39` | 输出 `99` | 远远越界 |
| `ir/shape_refusals_sprint185_wbtest.mbt:66` | 输入 `9`（limit=2） | 远远越界 |
| `ir/serialize_wbtest.mbt:135` | `node(0)` | 负号那一侧 |

`99` 与 `9` 只能证明「某个地方会拒绝」，证明不了 `limit` 属于哪一侧；而 `>=` 与 `>`
的差别**恰好只在** `idx == limit` 上。三处守卫的边界那一格从未被构造。

## 3. 新增用例

`ir/graph_boundary_sprint230_wbtest.mbt` 三条，每条都钉**两侧**：

- **`Graph::node`**：`node(2)`（最后一个合法 id）读出 `id == 2`；`node(3)`
  （`input_count + size`）必须报 `"graph node 3 does not exist"`。
- **`add_node`**：limit 为 2 时用输入 `1`（刚定义的节点）→ 成功；再往后 limit 为 3，
  用输入 `3` → `"node input 3 is not yet defined"`。顺带用 `node(2).inputs == [1]`
  反证上一步真的追加了节点。
- **`set_outputs`**：`set_outputs([2])` 成功；`set_outputs([3])` 报
  `"graph output 3 is not defined"`，且拒绝之后 `outputs()` 仍是 `[2]`
  （守卫在写之前就退出，不是写一半）。

只压拒绝面不够：那样把守卫改成 `idx > limit` 一类的放宽仍无人看守，所以两侧都站了用例。

## 4. 定向破坏

逐行改一处，只跑 `moon test --target native -p walkzzz/torch/ir`，`finally` 里把原文写回：

| 落点 | rc | 结果 | 点名 |
|---|---|---|---|
| `:51` `>=` → `>` | 4294967295 | `PanicError`（越界取数组，不是守卫的 `IndexOutOfBounds`） | `ir/graph_boundary_sprint230_wbtest.mbt:48` |
| `:80` `>=` → `>` | 2 | 212 中 211 过 1 红 | `sprint230:60` |
| `:112` `>=` → `>` | 2 | 212 中 211 过 1 红 | `sprint230:75` |

还原后 `sha256(ir/graph.mbt)` 与破坏前一致（`restore True`）。

`:51` 这一条值得单独记住：**被杀的方式是 PanicError，不是守卫自己的错误**。
改写守卫没有让程序「安静地接受非法 id」，而是让下游的数组取址越界 —— 也就是说
这道守卫被绕过后并不是「行为变了」，而是「进程死了」。两者都算 kill，但后者说明
守卫是唯一挡在越界取址前面的东西。

## 5. 修后复扫

```
ir/graph.mbt   12 candidates / 10 valid / 10 killed / 0 survived / MS 1.0
```

## 6. 两处等价（不是「没测出来」）

- **`tensor/autograd.mbt:166` `while i >= 0` → `i > 0`**：`collect_order` 是后序遍历，
  `order[0]` 必然是「父节点数组为空」的那个节点；而任何带 `grad_fn` 的节点都至少有一个
  父节点。于是下标 0 那一格的 `grad_fn` 恒为 `None`，跳过它是无操作。
  `revisit_if`：出现「零输入却带 `grad_fn`」的算子（常数发生器）时这条失效。
- **`ir/planner.mbt:148` `prior >= 1.0e30` → `>`**：只在 `prior == 1.0e30` 时有差别，
  此时 `moved ∈ {1.0e30, 1.0e30 + switch_cost}`，而 `picked_cost` 初值就是 `1.0e30`、
  之后只会变成更小的值，严格的 `<` 永远不成立 —— 差别只在「continue」与「算完不采纳」，
  结果同值。`revisit_if`：哨兵换成非哨兵的大数、或比较改成 `<=` 时失效。
