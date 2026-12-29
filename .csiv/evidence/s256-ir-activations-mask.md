# S256 · 激活、对数概率、因果掩码与行散射进图（0.1.410，G12 第二切片）

- 版本：`0.1.410`（tag `v0.1.410`）
- 任务号：`S256`
- 风险档位：**M**
- 判据结论：`blocking: false`

## 1. 这一版解决什么

第一切片（0.1.409）接的六个算子都是「形状不动、逐元素」，属性一个都没有。这一组里有三个
带属性、一个三操作数：`leaky_relu` 的斜率、`log_softmax` 的轴、`tril` 的 `diagonal`、
`index_add` 的轴与行列表。判据的重心因此换了一处——**形状完全正确而属性被丢掉**是这一组
的主要错法，而那种错法在前一组几乎不可能出现。

## 2. 改了什么

| 文件 | 改动 |
|---|---|
| `ir/op.mbt` | 枚举 46 → 51（`Gelu` / `LeakyRelu` / `LogSoftmax` / `Tril` / `IndexAdd`）；`IndexAdd` 的 `arity` 是 **3**（第一版误放进 2 组，运行时立刻报 `expects 2 inputs, got 3`） |
| `ir/exec.mbt` | 五条执行路径：斜率 / 轴 / `diagonal` 从属性读，`IndexAdd` 把 index 操作数转成 `Array[Int32]` |
| `ir/shape_infer.mbt` | 一元同形；`LogSoftmax` 只校验轴；`Tril` 校验秩与 `diagonal` 的界 `[-cols, rows]`；`IndexAdd` 与 eager 同句——只有被散射轴允许不同 |
| `ir/serialize.mbt` | `parse` 追加五个拼写 |
| 三张穷举清单 + `backend_contract` | 计数 46/39 → 51/44，排除仍 7 |
| `ir/op_coverage_wbtest.mbt` | 新增一条合并用例（五个算子逐元素对拍、四类拒绝、`index_add` 轴 1） |
| `docs/errors.md` | 三行新消息（`tril` 两条、`index_add` 两条，逐字引用源文件） |
| 文档计数 | architecture / limits / acceptance / README / CHANGELOG 的 46→51、39→44；Phase 61；0.1.410 块 |

## 3. 定向破坏（10 处，9 杀 + 1 等价）

| # | 破坏 | 结果 |
|---|---|---|
| M1 | `Gelu` 接成 `@ops.silu` | 1 红 |
| M2 | `LeakyRelu` 丢斜率（恒 0.01） | 1 红 |
| M3 | `LogSoftmax` 丢轴（恒 -1） | 1 红 |
| M4 | 推断侧默认轴 `-1` → `0` | **存活，判为等价**：轴只用于范围校验，两个默认值在可达状态里都合法 |
| M5 | `Tril` 丢 `diagonal`（恒 0） | 1 红 |
| M6 | `tril` 的 `diagonal` 不设界 | 1 红 |
| M7 | `tril` 的秩不检查 | 1 红 |
| M8 | `index_add` 的 `src` 秩不检查 | 1 红 |
| M9 | `index_add` 的非散射轴不检查 | 1 红 |
| M10 | `index_add` 的轴写死成 0 | 1 红（加固后；首轮**存活**） |

**两种失败模式这一轮都出现过，都记在台账里**：

- **PATCH-MISS**：M2 首轮没落地——`moon fmt` 把 `LeakyRelu =>` 那一条压成了单行，我的补丁串
  还带着旧缩进。这正是 0.1.407 M3 的同一个坑，说明「改完先 `moon fmt`、再按格式化后的原文
  写补丁串」这条顺序必须固定在流程里。
- **污染（比 PATCH-MISS 更坏）**：破坏循环只在 `finally` 里恢复两个文件，所以从第 4 例开始，
  **另一个文件里上一例的改动还在**。M10 首轮「FAIL」其实是 M9 的红色被算到了 M10 头上；
  单独跑 M10 得到的是 PASS。修法是每轮先把两个文件都写回原快照再写本轮的改动。
  这一类错误会让「N 杀」这个数字整体不可信，而它不会自己暴露。

## 4. 数字

- `ir` 223 → **224**、全仓 1585 → **1586**；`moon check --deny-warn` 干净
- 门禁 `-QualityOnly` **37 / 37**（bump 前后各一次）
- CI `52494282848` · Release `52494283212`（v0.1.410）

## 5. 留给下一版的话

- **「属性丢了」在形状上永远看不出来。** 这一组每个算子都要一个「丢属性就红」的具体位置：
  `leaky_relu` 的负值槽、`log_softmax` 的 `[2,3]`（方阵看不出轴错）、`tril` 的 `diagonal=-1`、
  `index_add` 的轴 1。下一批（`sort` / `masked_select` / 比较族）要照这个规格写。
- **形状推断与 eager 必须是同一句话。** `index_add` 第一版把「散射轴必须同长」当成规则，
  而 eager 的规则是「散射轴的块数等于 index 长度」——MoE 往 2 行里散 3 块是常态。图侧拒掉
  合法输入比漏掉非法输入更难发现：eager 能算出来，图装载不了。
- **等价的破坏要写清楚为什么等价。** M4 的存活不是用例不够，是那个 fallback 只参与范围检查；
  把它记成「1 处等价」而不是「9 杀」以外的模糊措辞，下一轮才不会有人去补一条无意义的用例。
