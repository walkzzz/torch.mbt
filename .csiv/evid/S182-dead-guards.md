# S182 证据 — 同一句话报了两遍，第二遍永远不成立

日期 2026-12-26。基线 0.1.337（1299/1299），本轮 0.1.338（1308/1308）。

## 起点：上一版的三条「故意不可达」写错了性质

S181 把三处未覆盖分支标成「刻意不可达，写下来避免以后当漏测补」，其中第一条是
`avg_pool2d` 的 `out_h <= 0 || out_w <= 0`。这一轮按同一份覆盖率清单往下走时，先要
回答一个问题：`conv2d`、`max_pool2d`、`avg_pool2d` 三家都是「先判 kernel 越界、算出
`out` 之后再判一次」，为什么只有 `avg_pool2d` 被记进不可达清单？

因为只在它的分支旁边看到了「上一句已经先拒」这个解释。另外两家同样成立，只是一直
没人去核。

## 实测：三处的第二道守卫都是死代码

`ops/conv.mbt` 与 `ops/pool.mbt` 的算术：

| 位置 | 第一道 | 第二道 | 为何第二道恒假 |
|---|---|---|---|
| `conv2d` | `kh > padded_h \|\| kw > padded_w`（48 行） | `out_h64 <= 0 \|\| out_w64 <= 0`（53 行） | 已保证 `padded_h - kh >= 0`，`stride > 0`，整除商非负 ⇒ `out_h64 >= 1` |
| `max_pool2d` | `kernel > h \|\| kernel > w`（231 行） | `out_h <= 0 \|\| out_w <= 0`（236 行） | 已保证 `h - kernel >= 0`，`s > 0` ⇒ `out_h >= 1` |
| `avg_pool2d` | `kernel > h \|\| kernel > w`（27 行） | `out_h <= 0 \|\| out_w <= 0`（32 行） | 同上 |

三处 `raise` 的消息与第一道**逐字相同**（`conv2d kernel larger than padded input` /
`max_pool2d kernel larger than input` / `avg_pool2d kernel larger than input`）。

`max_pool2d` 的实测印证：`max_pool2d(zeros([1,1,2,2]), 3)` 报的是 231 行那句，
232 之后的那道永远轮不到。三个函数的合法形状仍正常返回，行为在删除前后完全一致
——这正是「无实现改动」的意思：删的是不可达路径，不是判据。

## 为什么这不是「无害的冗余」

1. **审计读到的是错的信息。** `if out_h <= 0` 读起来像「存在一种第一道不覆盖的越界
   情形」，而事实是不存在。下一个人若沿着它去找那种情形，会白走一轮。
2. **它污染覆盖率，并制造假缺口。** 覆盖率永远到不了它，清单上它就是一条「欠测试」；
   本轮开头正是按这个提示去补 `max_pool2d` 的测试，测完才发现一半的活是删代码。
   S181 的做法是写注释警告后来人别补——警告不如删除。
3. **两处报同一句话时，`docs/errors.md` 的「实现位置」指向哪一行是任意的。** 删掉一处
   让锚点唯一。

三处一并删除，原处各留一段注释写明算术上的理由（`padded_h - kh >= 0` + `stride > 0`），
免得下一次重构又把「第二道」加回来。

## 同族漏测的第三个、第四个

覆盖率清单里还有两组「这一族谁判了、谁没测」：

| 族 | 已测 | 漏测 |
|---|---|---|
| pooling/conv 的 kernel 越界 | `conv2d`、`avg_pool2d`（S181） | `max_pool2d`（`conv.mbt:237`） |
| accum 的 batch_size 判据 | `train_epoch_accum`（S169） | `train_epoch_mse_accum`（`accum.mbt:449`） |

实测（临时探针，实测后删除）：

```
max_pool k>in  -> InvalidArgument: max_pool2d kernel larger than input
max_pool k=0   -> InvalidArgument: max_pool2d kernel must be positive
max_pool s=-1  -> InvalidArgument: max_pool2d stride must be positive
max_pool rank3 -> InvalidArgument: max_pool2d expects a 4-D tensor
bs=0  mb=8     -> InvalidArgument: batch_size must be positive, got 0
bs=-5 mb=8     -> InvalidArgument: batch_size must be positive, got -5
bs=4  mb=0     -> InvalidArgument: micro_batch must be positive, got 0
bs=4  mb=9     -> InvalidArgument: micro_batch 9 exceeds batch_size 4
rank1          -> InvalidArgument: train_epoch_mse_accum expects [samples, ...] inputs
```

九条全中，行为即期望，所以写成的是断言而不是提案。

`train_epoch_mse_accum` 与 `train_epoch_accum` 一样有**顺序**：`batch_size=0, micro_batch=0`
必须由 batch size 答复。两处都钉了这条，因为它决定消息指向哪个旋钮。

## ir 层：公开入口的守卫全部无人防守

`Graph::new`、`set_outputs`、`execute`、`plan` 都是 pub，四条守卫在覆盖率上全空。
实测：

```
new(0)             -> InvalidArgument: graph requires at least one input
new(-3)            -> InvalidArgument: graph requires at least one input
set_outputs([99])  -> IndexOutOfBounds: graph output 99 is not defined
set_outputs([-1])  -> IndexOutOfBounds: graph output -1 is not defined
execute(0 inputs)  -> InvalidArgument: graph expects 1 inputs, got 0
execute(2 inputs)  -> InvalidArgument: graph expects 1 inputs, got 2
plan(g, [])        -> InvalidArgument: planning requires at least one backend
```

## 顺手清掉一个留了十三轮的探针

`train/accum_batch_size_sprint169_wbtest.mbt` 的头注释写着「临时探针（S169 选题，定稿前删）」，
之后一直在跑 `println` 而不是断言——改反比较它不会红。改成断言，测试条数不变。

## 覆盖率变化

| | S181（0.1.337） | S182（0.1.338） |
|---|---|---|
| 未覆盖行 | 475 | 467 |
| 未覆盖文件 | 44 | 41 |
| `ops/pool.mbt` | 1 | 0（守卫删除） |
| `ir/exec.mbt` | 1 | 0（补测） |
| `ir/graph.mbt` | 2 | 0（补测） |
| `ops/conv.mbt` | 2 | 1（剩 `inconsistent input shape`，结构不可达） |
| `train/accum.mbt` | 2 | 2（剩 `count == 0 continue`，未处理） |

## 回归

- `ops/pool_refusals_sprint182_wbtest.mbt`：2 条测试 / 5 断言（kernel 越界单钉；零 kernel、
  负 stride、低秩三条 + 合法形状仍跑）
- `train/mse_accum_refusals_sprint182_wbtest.mbt`：3 条测试 / 6 断言（batch_size 两个值 +
  顺序；micro_batch 两个值；低秩）
- `ir/graph_refusals_sprint182_wbtest.mbt`：4 条测试 / 7 断言（new 两个值；set_outputs 两个
  方向；execute 少/多/正好；plan 空后端）
- `train/accum_batch_size_sprint169_wbtest.mbt`：探针改断言，5 条断言

## 方法论语料

前十一轮里，S181 是第一个用覆盖率反向取证的轮次，但它把「走不到」当成了「不必管」。
这一轮把那条判断分开成两件事：

- **走不到，且不该存在** → 删（三处死守卫）
- **走不到，但该存在** → 写明为什么（`broadcast_index_map` 的零维分支、`nn/init` 兜底）
- **该存在，只是没人走** → 补测试（`max_pool2d`、`mse_accum`、`ir` 四条入口）

上一版把前两类混成了一句「故意不可达」。分清之后，未覆盖行数从 475 降到 467，且
少掉的三行是代码变短，不是测试变少。
