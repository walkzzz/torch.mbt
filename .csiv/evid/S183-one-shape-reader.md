# S183 证据 — 同一字段两套解析器，其中一套的报错从不出现

日期 2026-12-26。基线 0.1.338（1308/1308），本轮 0.1.339（1312/1312）。

## 起点：S182 的尾巴

S182 删掉三处死守卫后，覆盖率清单上 `ir/model.mbt` 还挂着 4 行，全部集中在同一段
（`model.mbt:205-234`）——那是 `model_from_json_string` 里**第二次**解析 `graph.inputs`
的代码。

S178 曾核过这段里的 `dims.push(n.to_int())`（216 行），结论是「被 `Graph::from_json` 的
`graph input shape holds a non-integer` 兜住」。当时只核了这一处截断，没有回头问一个更基本
的问题：**如果整段都被 `graph_from_json` 兜住，那这四条 `raise` 是什么？**

## 实测：四条全部报的是另一套消息

改 `bundle_model().to_json_string()` 的 `"inputs":[[2,4]` 一处，四种坏值：

```
frac -> IoError: graph input shape holds a non-integer
cell -> IoError: graph input shape holds a non-number
row  -> IoError: graph inputs must be an array of shapes
none -> IoError: graph document has no array field inputs
```

对照 `model.mbt` 那四句：**一条都没出现**。原因是顺序——`model_from_json_string` 在
`model.mbt:170` 先调 `graph_from_json`，坏文档在那里就被拒了（`serialize.mbt:212-222`），
`model.mbt:205-234` 只对**已经合法**的 `inputs` 执行，因此它的四条 `_ =>` 分支结构上不可达。

## 这不是「删死代码」，是「两份解析器并成一份」

删掉四条 `raise` 不行——`shapes` 的结果是必需的（`Model::new` 用它校验权重声称的 slot 形状），
所以那段代码**会执行**，只是错误分支不会。真正的问题是**同一字段被读了两遍**：

| | 谁读 | 用什么消息 |
|---|---|---|
| 图文档 | `graph_from_json`（serialize.mbt:212-222） | `graph input shape holds a non-number` 等 |
| 模型文档 | `model_from_json_string`（model.mbt:205-234） | `model graph input shape is not numeric` 等 |

两份读同一字段、各有各的词汇，其中一份的词汇永远不会被用户看到。而两份会漂移：改了一边的
口径，另一边不会跟着变，且没有任何测试会发现（因为另一边跑不到）。

修法：把 `serialize.mbt` 里那段抽成 `pub fn input_shapes_of(value)`，`graph_from_json` 与
`model_from_json_string` 共用。结果：

- 模型文档对 `inputs` 的词汇与图文档**完全一致**
- `model.mbt` 少 30 行
- 覆盖面从 4 行未覆盖归零（不是「补测试」，是代码不存在了）

## 用户可见的差别只有一句

非法 `inputs` 的模型文档，报错从 `model graph input shape is not numeric`（从来不会出现）
变成 `graph input shape holds a non-number`。合法文档装载结果一字未变——`bundle_model()`
往返在测试里断言了（`s183_refusal(base) == "no error"`）。

`docs/errors.md` 不需要改：那四句从未登记。**它们不在文档里，正是它们不存在的旁证**——
前几轮每次新增消息都要登记，这四条从来没有被登记过，因为没有人被它们拦住过。

## 覆盖率与回归

| | S182（0.1.338） | S183（0.1.339） |
|---|---|---|
| 未覆盖行 | 467 | 463 |
| 未覆盖文件 | 41 | 40 |
| `ir/model.mbt` | 4 | 0（30 行变 7 行） |

回归 `ir/model_shape_envelope_sprint183_wbtest.mbt` 四条：

1. `[[2.5,4]` → `graph input shape holds a non-integer`
2. `[["a",4]` → `graph input shape holds a non-number`
3. `[7,[4,3]` → `graph inputs must be an array of shapes`
4. 字段改名 → `graph document has no array field inputs`；且原样的 bundle 仍能装载

四条钉的是**存活的那套词汇**，因此被删的那套若有人加回来，立刻会与这四条冲突。

## 方法论语料

S182 的教训是「走不到且不该存在 → 删」。这一轮补一条更细的：**「会执行但错误分支不可达」
不是死代码，而是「同一件事被做了两遍」的信号**。

判断路径：

1. 看到不可达的 `raise`，先问它所在的**函数**是不是也会执行
2. 会执行 → 结果被谁用？如果另一处也在算同样的结果，就是重复实现 → 合并
3. 不会执行 → 整段删（S182 的三处守卫）

若只盯「这条 raise 不可达」，会得出「补个测试」或「写注释说不可达」的结论——两条都不对：
补测试永远补不到，写注释则把一份重复实现合法化。
