# S244 / 0.1.398 —— 原地写保护（G02）+ `padding_idx`（G09）

外部复核清单 `mtorch-缺口总清单-0.1.396.md` 第 11 节顺序的第 2、4 项。G02 是该清单里
唯一标 **P0** 的一条；G09 与 G08 同属「Qwen3 / minimind 训练闭环的刚需」，G08 的
`ignore_index` 已在 0.1.397 落地，这一版补 `padding_idx`。

## 1. G02：图建好之后被改写的权重，反向必须拒绝

### RED（改前）

`probe5` #65 的复现形状，用 `set_at` 走库自己的写入口（原探针直接写 `x.data[0]`）：

```text
x = from_data([1, 2], requires_grad=true)
y = sum(x*x)
x.set_at([0], 10)      // 缓冲区已经是 [10, 2]
y.backward()
=> x.grad = [20, 4]    // 新值的导数，当作前向那个值的梯度汇报
```

改后同一段抛：

```text
InvalidArgument: one of the tensors needed for gradient computation was modified in
place after the graph was built (tensor #7, shape [2], version 0 -> 1); rebuild the
graph after the write, or detach the destination
```

| 用例 | 改前 | 改后 |
|---|---|---|
| `s244 a write after the graph is built is refused` | `grad[0] = 20`，无异常 | `InvalidArgument`，消息含 `tensor #` 与 `version 0 -> 1` |
| `s244 the refused call leaves the accumulated gradients untouched` | `grad` 被填成 `[20, 4]` | 核对在写缓冲之前，`grad` 仍是 `None` |
| `s244 an optimizer step invalidates a graph built before it` | 第二遍反向按新权重算 | `InvalidArgument` |
| `s244 the training loop keeps working across steps` | 通过 | 通过（每步移动计数器，下一次前向重新快照） |
| `s244 adam bumps the counter only for parameters that moved` | 无此概念 | 有梯度的参数 `version=1`，无梯度的 `0` |

### 定向破坏（负向证明）

| 破坏 | 改动 | 变红的用例 |
|---|---|---|
| A 去掉版本核对 | `check_versions(order)` → `ignore(order)` | 5 条：`inplace_guard` 4 条 + `version_guard` 的优化器条 |
| B 优化器不移动计数器 | `p.mark_modified()` → `ignore(p)`（`optim/sgd.mbt`） | 2 条：优化器失效条、训练循环条（后者钉的是 `version_count == 3`） |
| C gather 不看 `padding_idx` | `idx[i] == padding_idx` → `idx[i] == 2147483647` | 3 条：pad 行零梯度、ops 直调、三步训练后仍为 0 |

三次破坏后 `git status` 只剩本轮的预期改动，文件已按 sha 还原。

### 诚实边界

`data` 是对可变数组的公开字段，`x.data[i] = v` 没有写屏障可以挂。所以「拒绝被改过的
图」覆盖的是库自己的写入口：`set_at`、`SGD` / `Adam` / `RMSprop` 的 `step`、
`Embedding::load_table`、检查点装载，以及显式声明 `mark_modified()`。

这条边界写进了 `docs/limits.md` §1（「原地写的可观察范围」），也写进
`Tensor::version_count` 的文档注释。**没有**假装它覆盖了 `data[i] = v`：假装的代价是
调用方以为保护在，实际一直在裸奔。原探针 #65 若逐字重跑（直接写 `data`），仍然静默；
补一句 `x.mark_modified()` 后与 `set_at` 同路。

`detach()` 共享同一块缓冲区，经 detach 的写不计入原张量的计数器 —— 这也是「视图一律
物化、strides 只是元数据」这条已登记限制的必然结果，`limits.md` §1 有出处。

## 2. G09：`padding_idx`

| 用例 | 改前 | 改后 |
|---|---|---|
| pad 行初值 | 随机均匀 | `0.0`（PyTorch 同口径） |
| pad 行梯度 | `2.0`（两次 pad 查表散射） | `0.0` |
| 不传 `padding_idx` | `grad[0] = 1.0` | 不变 |
| `padding_idx = 5`（行数 3） | 接受，永不命中 | `IndexOutOfBounds: Embedding padding_idx 5 outside [-1, 3)` |
| `padding_idx = -2` | 接受，永不命中 | 同上（`-1` 是唯一合法的「无」） |
| ops 直调 `embedding_gather(..., padding_idx=0)` | 无此参数 | pad 行零梯度，其余照常 |
| 三步 SGD 后 pad 行 | 被拉走 | 仍为 `0.0` |

判据放在**构造点**而不是 `apply`：`-2` 这类值不会等于任何索引，前向查表与反向散射都
永远不命中 —— 那是一个看起来装好了、永远不会触发的保护。

## 3. 门禁

- `moon test`：全仓 **1478/1478**（0.1.397 为 1464，本版 +14）。
- 包级：`tensor` 137/137、`optim` 170/170、`nn` 207/207、`ops` 355/355。
- `node scripts/check_errors.mjs`：`ok: true`，新增三条消息登记进 `docs/errors.md`。
- 定向破坏 3 次，`git status` 还原干净。
