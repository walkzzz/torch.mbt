# S248 / 0.1.402：平铺、拉伸与按轴 top-k

外部复核输入：`D:\forPycharm\mtorch-缺口总清单-0.1.397.md` §10 第 5 项（G11 后半）。
风险档位：**M**（公共 API 新增 + 一条既有 API 的语义扩展）。

## 1. 问题是什么

`G11` 后半列了三处：

1. 没有 `repeat`：decoder 里把位置表 / 掩码从 `[1, L]` 长到 `[B, L]` 只能手写索引循环；
2. 没有 `expand`：同上，且手写版本没有"只允许把长度 1 的轴变宽"这条校验，`2 → 3` 会
   悄悄按截断读；
3. `topk` 没有 `dim`："每列取 top-k" 只能写成转置 + `topk` + 转置。

这三处的共同失败方式是**梯度**而不是数值：手写的平铺循环只给一份拷贝挂上梯度，其余
`repeats - 1` 份的梯度进了虚空——loss 照降、梯度偏小，测试不报错。

## 2. 做成了什么

- `ops/repeat.mbt` 新增：`repeat(t, repeats)`（右对齐平铺、反向累加）与
  `expand(t, shape)`（只拉伸长度 1 的轴、支持 `-1` 占位、反向求和归约）。
- `ops/topk.mbt` 重写为 `sort` + `narrow`，加 `dim`、`largest` 具名参数；
  `k` 的范围校验 `1 <= k <= size` 保留在 `topk` 入口。
- `ops/sort.mbt` 的输出偏移改用输出自己的连续 strides，与输入偏移分开。

## 3. 定向破坏（负向证明，七个）

`moon test -p walkzzz/torch/ops` 全量（323 条）在每次破坏后重跑，脚本
`break248.py`（工作区，不随仓库发布）。

| 编号 | 破坏 | 杀掉 | 杀的用例 |
| --- | --- | --- | --- |
| D1 | `repeat` 反向赋值而非累加 | 1 | `s248 repeat gives every copy its share of the gradient` |
| D2 | `repeat` 用 clamp 代替 `% size` 平铺（即"用 expand 实现 repeat"） | 2 | `tiles along each axis`、`every copy its share…` |
| D3 | `sort` 输出用输入的 stride 偏移 | **0** | —— **状态构造不出来，见 §4** |
| D4 | `topk` 忽略 `dim`（强制末轴） | 2 | `topk takes a dim…`、`topk's gradient…` |
| D5 | `expand` 反向赋值而非求和 | 1 | `expand widens a size-1 axis without tiling` |
| D6 | `expand` 把 `-1` 当成字面尺寸 | 1 | `expand accepts -1 as keep-this-axis` |
| D7 | `topk` 的范围校验放宽成 `k > size + 1` | 1 | `topk refuses k larger than the axis`（本轮补） |

合计杀 8。D7 首轮是 0 杀，补了 `k = size + 1` 的用例后才杀到——先排除"用例缺失"再谈
"改动无用"。

## 4. D3 为什么是 0 杀（诚实边界）

不是用例不够，是**那份状态在本库造不出来**。实测（2026-12-29，`moon test` 探针）：

```
shape=[3, 2] strides=[2, 1] contig=true
```

`Tensor::transpose` 返回的是**复制**（`tensor.mbt` 的 `contiguous` 注释："V0.1 tensors
are always contiguous"），所以任何可达张量的 `strides == contiguous_strides(shape)`，
两处偏移恒等，破坏在语义上是恒等变换。

那么这条改动要不要留？留，理由写进代码注释与本表：一旦将来出现 stride 视图算子，
合并两处偏移会**静默错排**（数值对、布局错），而这种错没有数值断言能抓到。它是防御，
不是本轮的修复项，证据文件里不把它算成"已加固"。

对应地，`ops/limits.md` §3 新增一行把这条边界写死；测试注释里也写了"这条测的是
`sort` 的不变量（输出恒连续 + 按轴有序），不是非连续输入"。

## 5. 契约改写 / 新增消息

`docs/errors.md` 新增 5 行（`check_errors.mjs` 由红转绿）：

- `topk k=\{k} out of range for size \{size}`
- `repeat count \{r} is negative`
- `repeat needs at least \{rank} counts, got \{out_rank}`
- `expand cannot drop axes: `
- `expand cannot widen axis \{k} from \{have} to \{want}`

`topk` 的 `k` 上界此前是内联在末轴实现里的（`k > size` 只有一处、且无声）；挪到统一入口
后句式变了，属**用户可见**变更，登记在 `CHANGELOG.md` 的「变更」小节。

## 6. 量化

- 全仓 `moon test`：1522 → **1532**（+10；`-p walkzzz/torch/ops` 313 → 323，+10）。
- `moon check --deny-warn`：通过。
- 门禁：`quality_gate.ps1 -QualityOnly` 37/37。
- 发版：CI / Release / 注册表结果见本轮 `docs/release-tags.md` 已用表与台账 `state.json`。

## 7. 复跑

```
cd D:\forMoonbit\torch.mbt
moon test -p walkzzz/torch/ops          # 323
moon test                               # 1532
pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly
node scripts/check_errors.mjs
node scripts/check_roadmap_versions.mjs
```
