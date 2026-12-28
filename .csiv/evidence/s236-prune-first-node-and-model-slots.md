# S236 / 0.1.389 证据：「第一个节点」与「上界那一格」，同一个形状的第六次

日期：2026-12-28 · 任务：S236 · 版本：0.1.389 · 线：src

## 1. 变异扫描（`moon test --target native` 为杀死口径）

六个面，`--seed 2351`、`--max 400`、`--syntax-cmd "moon check --target native"`，
六面并行跑完各一次（同一轮同一口径，不跨轮拼数字）。

| 面对 | 文件 | 候选 | killed | survived | 状态 |
|---|---|---|---|---|---|
| 自动微分 | `tensor/autograd.mbt` | 7 | 6 | **1**（`:166`，历史判等价） | ok |
| 比较 | `tensor/compare.mbt` | 9 | 9 | 0 | ok |
| 图属性 | `ir/attr.mbt` | 1 | 1 | 0 | ok |
| 计划审计 | `ir/audit.mbt` | 11 | **11** | 0 | ok |
| 模型 | `ir/model.mbt` | 13 | **13** | 0 | ok |
| 剪枝 | `ir/prune.mbt` | 24 | **22** | **2**（`:60` `:78`，本轮判等价） | ok |

合计 65 候选。轮前是 9 个 survivor（`audit:45`、`model:43`、`model:112`、
`prune:29/:31/:60/:78/:104/:106`），轮后剩 3 个，且 3 个都带可复核的等价理由。

## 2. 真缺口一：输出**就是**第一个节点

`ir/prune.mbt` 的六条 survivor 全在同一个从未构造过的格：**输出（或边、或根）恰好是第 0 个节点**。

```text
:29   if id >= input_count        // 输出是不是节点
:31   if pos >= 0 && pos < n      // 下标
:104  if id >= input_count        // dead_node_count 的同一条（同一个循环写了两遍）
:106  if pos >= 0 && pos < n
```

既有夹具 `ir/prune_wbtest.mbt:3`（`x -> relu -> {dead relu, add}`）输出指向 `add`（id 3），
第一个节点只是**被消费的一方**，从来不是输出本身。于是 `id == input_count`（等值线）
与 `pos == 0`（下标下界）两格都没有用例；`>=` 改成 `>` 后四个变异体全活。

新增 `ir/prune_first_node_sprint236_wbtest.mbt`：

1. 单节点图 `x -> relu`，输出就是它：`size()==1`、`dead_node_count()==0`、剪完
   `p.outputs()[0] == 1`，且 `execute(p)` 与 `execute(g)` 逐元素相同（`[-1.5, 2.0] -> [0.0, 2.0]`）。
2. `x -> relu(a) -> relu(b)` 但输出只要 `a`：尾巴该被剪，`dead_node_count()==1`，
   剪完只剩一个节点、输出仍是 `1`，行为不变。

定向破坏（逐行改一处、只跑 `walkzzz/torch/ir`、`finally` 还原后比 SHA256，四次 `sha_ok: true`）：

| 行 | 变异 | 结果 | 点名 |
|---|---|---|---|
| `:29` | `>=` → `>` | killed（rc=2） | `prune_first_node_sprint236_wbtest.mbt:32` 与 `:63`，`IndexOutOfBounds` |
| `:31` | `pos >= 0` → `pos > 0` | killed（rc=2） | 同上两条 |
| `:104` | `>=` → `>` | killed | `prune_first_node_sprint236_wbtest.mbt:35`，`1 != 0` |
| `:106` | `pos >= 0` → `pos > 0` | killed | 同上 |

## 3. 真缺口二：`Model` 的权重槽上界与「多个数据输入」

```text
:43   if slot < 0 || slot >= graph.input_count()
:112  taken = taken + 1
```

`:43` 改成 `>` 后存活，理由与上一条同族：`slot == input_count` 从没构造过。被放过的槽位
**不在** `0..<input_count` 里，`forward` 的那个循环根本走不到它 —— 权重被静默丢弃，
图照跑、结果照出，只是少算一项。新增用例在构造点就要求它拒绝：
`"InvalidArgument: weight slot 1 is not a graph input"`，并以 `slot = -1`
（下界那一格）与 `slot = 0`（合法对照）各一条，防止「构造器什么都不收」也能满足断言。

`:112` 改成 `-` 后存活，因为既有夹具的模型**只有一个**数据输入：`taken` 只被写一次就不再被读，
加减等价。两个数据输入时第二个下标会变成 `-1`。新增两条用例：`[2]+[2]` 求和的
`forward([a, b])` 得 `[11.0, 22.0]`，再用 `[1,10]` 与 `[100,1000]` 一组确认是**按槽位顺序**
读的（不是交换对称）。定向破坏：`:43` killed、`:112` killed（均为 panic 路径）。

## 4. 真缺口三：`ExecPlan::audit` 的节点 id 上界

`ir/audit.mbt:45`：`if id < n_inputs || id >= n_inputs + n_nodes`。
既有用例（`ir/audit_drift_sprint12_wbtest.mbt:53`）喂 `0` 与 `99`：一头是输入，一头是远越界。
`id == n_inputs + n_nodes`（恰好一个节点之后）没有构造过，`>=` → `>` 后存活。
被放过之后会去读 `nodes[(id - n_inputs)]` —— 不是「这个计划跑不了」的诊断，而是越界取址。

新增 `ir/audit_node_boundary_sprint236_wbtest.mbt`（`split_graph()`：输入 1、节点 2，上界恰为 3）：

- `node_ids = [1, 3]` → 恰好一条问题：`"assignment #1 points at value 3, which is not a node"`；
- `node_ids = [1, 2]`（最后一个**真**节点）→ 零问题且 `is_executable` 为真，
  否则上一条只是在压「所有 id 都被拒」。

定向破坏 `:45`：killed（panic 路径，`nodes[2]` 越界）。

## 5. 本轮判等价的两个（带 `revisit_if`，不记假待办）

`ir/prune.mbt:60`（`remapped.push(remap[parent])`）与 `:78`（`new_outputs.push(remap[pos])`）
的 `>=` → `>` 都存活，理由是同一个结构性恒等式：

> **保留下来的第 0 个节点，其重映射后的 id 恒等于 `input_count`。**

`:54-74` 按**定义顺序**升序压实：`remap[pos] = out.add_node(...)`，`out` 的 id 从
`input_count` 起连续编号。第 0 个节点若被保留，它就是第一个被重映射的节点，于是
`remap[0] == input_count`；若没被保留，则没有任何保留节点引用它（引用会把 `keep[0]` 置真，
`:41-46`），也没有输出指向它（同理 `:29-35`）。两条分支合起来，凡是走到 `:60`/`:78`
且 `src == input_count` 的情形，都必然有 `remap[0] == 0 + input_count`，即
`push(remap[..])` 与 `push(src)` 是同一个数。

因此这两个变异体**不是**「边界没测到」，而是被「升序压实 + 引用即保留」这对不变量挡住。

`revisit_if`：压实改成不保序（例如按拓扑重排或按 op 归类），或引入「被引用却仍可剪」的规则
（例如常量共享、环外提升），此等价立即失效 —— 届时 `:60`/`:78` 会变成真假待办。

`tensor/autograd.mbt:166`（`while i >= 0` 的后序根）沿用历史结论：后序首元素必无父节点。
`revisit_if`：出现零输入却带 `grad_fn` 的常数发生器。

## 6. 复扫与收口

同轮同口径复扫六面：`audit` 11/11、`model` 13/13、`prune` 22/24、`compare` 9/9、`attr` 1/1、
`autograd` 6/7（唯一 survivor 为 `:166` 等价）。九个 survivor 里 7 个被新用例杀掉，
2 个（`:60` `:78`）判等价并写明理由 —— 没有一条被记成假待办。
