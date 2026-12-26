# S185 证据 — 删掉一处守卫后，没有去找它的兄弟

日期 2026-12-26。基线 0.1.340（1314/1314），本轮 0.1.341（1317/1317）。

## 起点：一次「只修了看得见那一半」的复盘

S182（0.1.338）删掉 `ops/conv.mbt` 与 `ops/pool.mbt` 里三处死守卫，证据写得很完整：算术、
为什么留着有害、删后行为等价。但**没有做一步**：问「这个模式在别处还有没有」。

证据里甚至有一句话把范围限定死了：「`avg_pool2d` 的 `out_h <= 0` 是上一句落位之前留下的残留」
——把它当成一次性的抄写事故，而不是一个会复制的模式。

## 实测：`ir/shape_infer.mbt` 里还有两份

`moon coverage analyze`（0.1.340 后）显示：

```
ir/shape_infer.mbt:260  max_pool2d window larger than input   <-- UNCOVERED
ir/shape_infer.mbt:442  avg_pool2d window larger than input   <-- UNCOVERED
```

读代码确认结构完全相同：

| 位置 | 第一道 | 第二道（恒假） |
|---|---|---|
| `shape_infer.mbt:254` / `:259` | `k > x[2] \|\| k > x[3]` | `oh < 1 \|\| ow < 1` |
| `shape_infer.mbt:436` / `:441` | `k > x[2] \|\| k > x[3]` | `oh < 1 \|\| ow < 1` |

线索在注释里：`MaxPool2d` 那段带一句「Checked before the division, as `ops.max_pool2d` and
`avg_pool2d` do」，而 `AvgPool2d` 那段**连注释都没抄全**。也就是说这段是从 `ops/` 抄来的，
抄的时候把守卫一起带过来了；S182 删掉源头的守卫，抄件留在了这里。

删两处（各留注释注明算术理由与它是 S182 删除的第三份拷贝）。行为等价：`k <= x[2]`、
`stride >= 1`（247/433 行判过）⇒ 商非负 ⇒ `oh >= 1`。

## 同一族的第三类：不可达但该保留

`infer_shapes` 里 `node \{n.id} reads value \{idx} before it is defined` 也零覆盖。但它
**不该删**：删了之后 `values[idx]` 越过边界会 panic，而这里要的是一条消息。

它是不可达的——`Graph::add_node`（`graph.mbt:78-83`）在追加时已拒同样的引用，而 `Graph`
只能经 `add_node` 构造，`graph_from_json` 也走 `add_node`（`serialize.mbt:274`）。

于是这是 S182 三类里的第二类：**走不到但该存在 → 写清为什么**。原处补了注释，说明「不是第二道
判据，是索引安全边界」。可达的是 `add_node` 那句（`node input 9 is not yet defined`），由测试
第 3 条钉住。

## 三处测试

`ir/shape_refusals_sprint185_wbtest.mbt`：

1. `Conv2d` 的 `conv2d window larger than padded input`（`shape_infer.mbt:234`，**可达且零覆盖**，
   这一条不是删代码，是补测）+ 合法 kernel 仍 verify
2. `MaxPool2d` / `AvgPool2d` 的 `window larger than input`（删了第二道之后，命中的是第一道）
3. `add_node` 的 `node input 9 is not yet defined` + 合法图仍 verify

## 覆盖率

`ir/shape_infer.mbt` 由 3 行未覆盖降到 1 行（剩下的正是那条索引安全边界）。

## 方法论语料

S182 的教训是「走不到且不该存在 → 删」。这一轮补的是**删之后要做的事**：

**删一处之后，用「同一条算术」或「同一句话」去全仓搜一遍。** 具体做法：

- 按判据搜：`out_h <= 0`、`oh < 1`、`out_w <= 0`、`ow < 1`（本轮用的就是这一组）
- 按消息搜：同一句消息出现在几个 `raise` 里，就说明同一件事被判断了几次
- 按注释搜：「as `ops.xxx` does」这类借用说明，往往标着代码的来源，而源头可能已经改过

本轮三处都用了，代价是三行 grep。S182 没做，代价是一整个版本号。

另一个更细的点：**S181 写下的「走不到所以不必测」这条规则本身是错的**，而且它后来被引用
（S182 的证据、`conv_refusals_sprint181_wbtest.mbt` 的文件头都引用过）。本轮把文件头改成
「这句话被证伪了两次」，而不是删掉不提——错的规则留在原地比留着更贵，因为它会被下一轮当
先例引用。
