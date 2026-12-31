# S301 — 同形操作数免恒等映射推广到掩码/极值/选择/填充/筛选（0.1.456）

## 问题与方向

0.1.455 只在 `ops/elementwise.mbt::binary_op` 的广播分支里跳过「与 `out_shape` 同形操作数」的
`0..n-1` 恒等映射；其余调用 `broadcast_index_map` 的位置仍对每个操作数各建一张表：
`cmp_mask`（5 种比较）两操作数、`ops/extremum.mbt::extremum`（`maximum`/`minimum`）两操作数、
`ops/select.mbt::select` 三操作数（`condition`/`a`/`b`）、`masked_fill` 两操作数、
`ops/where_like.mbt::masked_select` 两操作数。`select(c, a, b)` 三操作数同形时白付三张
`n` 长度映射的分配与填充，前向与反向都要多一次间接寻址。

## 实现

- `ops/util.mbt::optional_broadcast_index_map(out_shape, target) -> Array[Int32]?`：
  `target == out_shape`（数组逐项相等）返回 `None`，否则返回 `Some(broadcast_index_map(out_shape, target))`。
  隐私（`fn`，不进 `ops/pkg.generated.mbti`）。`None` 分支的越界前提与 0.1.455 相同：
  调用方均先经 `broadcast_shape` 接受操作数对，`out_shape` 的元素数覆盖每个 `k`。
- `ops/elementwise.mbt::binary_op` 改调该助手（行为不变，0.1.455 的 `ai/bi : Array[Int32]?` 原地保留）。
- `ops/elementwise.mbt::cmp_mask`：`ai/bi` 改 `optional_broadcast_index_map`，前向逐元素 `match` 取 `ia/ib`。
  掩码输出仍为 `F32`、无梯度、`materialise_cmp` 文案不变。
- `ops/extremum.mbt::extremum`：前向与反向闭包都改 `match` 取 `ia/ib`；`share_a` 预物化、
  NaN 取 `av` 优先与并列半梯度（`0.5`）逻辑一行未改。
- `ops/select.mbt::select`：`ci/ai/bi` 三个可选映射；前向取 `ic/ia/ib`，反向仅在 `take_a`
  分支里对选中一侧取 `ia` 或 `ib`。
- `ops/select.mbt::masked_fill`：`ti/mi` 可选；前向取 `im/it`，反向仅在 `keep[k]` 时取 `it`。
- `ops/where_like.mbt::masked_select`：`ti/mi` 可选；前向仅当 `mask` 非零时取 `it` 并 push 到
  `picked`，输出形状 `[m]` 与反向按 `picked` 累加不变。
- 所有前置校验（`require_number`、`check_compatible`、`check_mask_device`、`broadcast_shape`）
  的顺序与报错文案、`numel_of` 的 0 元素短路均未动。

## 测试与门禁

新增 `ops/identity_map_sprint301_wbtest.mbt` 7 条：

- 判据边界：`optional_broadcast_index_map` 在 6 组同形（含 rank 0、`[2,0,3]`、`[0]`）返回
  `None`；12 组更短/拉伸/标量/前置 1 轴不同形（`[1,4,6]` vs `[4,6]`）返回 `Some` 且值逐项等于
  测试内旧除法映射 `s301_old_map`。
- 比较掩码：5 种比较 × F32/I32 × 15 组形状（同形、偏置/行/列广播、双侧互换、标量两侧、
  rank-3/rank-4、空输出 `[2,0]`）前向与旧双映射路由逐位一致，输出恒 `F32` 且不追踪梯度；
  另 `equal_mask(x, x)` 为全 1、NaN 位为 0。
- `maximum`/`minimum`：各 13 组形状前向（无梯度与带梯度叶子）与旧路由逐位一致，
  双叶子 `grad` 逐位一致；空输出 `[2,0]` 保持为空。
- `select`：14 组形状（含 BOOL 条件、标量条件/数据、rank-3/rank-4）前向与 `a`/`b` 双叶子
  梯度逐位一致，空输出前向一致。
- `masked_fill`：11 组形状（含 BOOL 掩码、`value=-100.0`、标量掩码、rank-3/rank-4）前向与
  `t` 梯度逐位一致，空输出前向一致。
- `masked_select`：13 组形状（含 BOOL 掩码、标量掩码/数据、数据广播、rank-3/rank-4）
  输出数据与形状 `[m]` 一致，可导路径 `t` 梯度逐位一致；空输出为 `[0]`。
- 特殊值/兼容/拒绝：`maximum`/`minimum` NaN 位置（左右各一）与并列取 `a`；`select` 中
  NaN 与非零负值条件为真；4 个入口在 `no_grad` 下 `requires_grad == false` 且 `graph_size == 1`；
  `less`/`maximum`/`select`/`masked_fill`/`masked_select` 的 dtype 拒绝文案均为
  `DTypeMismatch: operands have different dtypes: f32 vs i32`；`maximum(bool, bool)` 仍以
  `maximum on a bool tensor is not defined: bool is a mask, not a number` 拒绝。

全仓 native 1817 → 1824。

## 同进程 A/B 基准

`cmd/identitybench`：旧「每操作数一张除法映射 + `tracked_output`」路由留在同进程作参照，
先逐元素比较 `mismatches` 再计时；输入均 F32，5 轮 × 20 次取最快，连续 3 次
（2026-12-31，本机 native release）：

| 算子 | 形状 | old ms | new ms | 倍数 |
| --- | --- | --- | --- | --- |
| `equal_mask` | `[512,768] vs [512,768]` | 9.13–9.96 | 3.07–3.43 | 2.90–2.98× |
| `less` | `[512,768] vs [512,768]` | 8.44–9.66 | 2.66–3.42 | 2.83–3.28× |
| `less` | `[512,768] vs [768]` | 6.98–8.07 | 3.99–4.86 | 1.64–1.75× |
| `maximum` | `[512,768] vs [512,768]` | 8.93–10.95 | 3.78–4.64 | 2.36–2.46× |
| `maximum` | `[512,768] vs [768]` | 7.53–9.24 | 4.84–5.76 | 1.55–1.60× |
| `select` | `cond/a/b [512,768]` | 11.47–12.98 | 2.96–3.18 | 3.65–4.38× |
| `select` | `cond[512,768] a[512,768] b[768]` | 10.28–11.84 | 4.21–4.55 | 2.43–2.81× |
| `masked_fill` | `[512,768] mask[512,768]` | 8.21–9.14 | 2.41–2.89 | 3.16–3.55× |
| `masked_fill` | `[512,768] mask[512,1]` | 8.03–9.76 | 3.33–4.24 | 2.30–2.42× |
| `masked_select` | `[512,768] mask[512,768]` | 7.95–9.86 | 2.41–2.75 | 3.31–3.59× |
| `masked_select` | `[512,768] mask[1,768]` | 8.84–9.02 | 3.80–4.34 | 2.08–2.36× |

每次 `mismatches=0`。同形操作数越多、省掉的映射占比越大，增益越高：三操作数同形的
`select` 最高（3.65–4.38×），单侧仍需广播时只剩另一侧免映射（`maximum`+偏置最低 1.55–1.60×）。
往返计时包含参照路由的 `tracked_output` 开销（新旧两侧一致），仅比较前向，不含反向。

## 发布核验

- 占号提交 `9ab11b5`（0.1.456，src 线）；门禁 37/37；tag `v0.1.456`。
