# S302 — 索引类核去逐元素逐轴除法（`strided_offsets` 与末轴 slab）（0.1.457）

## 问题与方向

0.1.455–0.1.456 已把广播族（`binary_op`、`cmp_mask`、`extremum`、`select`、`masked_fill`、
`masked_select`）的逐元素除法映射清掉，但索引拷贝类核仍在前向拷贝与反向散射两处各自重复
`flat / out_stride % out_dim`：

- `ops/index.mbt::permute`：按 `order[d]` 重排坐标后逐轴除法求源偏移，前向与反向各算一遍。
- `ops/index.mbt::narrow`：同形裁剪，前向与反向各算一遍坐标再 `+ start * in_strides[d]`。
- `ops/gather.mbt::gather`：每元素对全部 `rank` 条轴做除法求非 `dim` 坐标偏移、`dim` 坐标读
  `selector[flat]`，前向连同索引校验（非整数、`Double` 域范围、`inf`）逐元素执行。
- `ops/take_rows.mbt::take_rows`：每元素对每条尾轴 `rest / stride` 与 `rest % stride`。

## 实现

- `ops/util.mbt::strided_offsets(out_shape, strides) -> Array[Int32]`（私有，不进
  `ops/pkg.generated.mbti`）：对 `out_shape` 的每个 row-major flat 索引走坐标里程表，
  `offset = sum coord_k * strides_k`；最内轴前进一步 `s += strides[k]`，回绕
  `s -= (out_dim - 1) * strides[k]` 并向左进位，均摊 O(1)。`n > 0` 才走循环；`numel_of`
  仍是唯一形状判据。返回值与旧除法公式逐项相同。
- `ops/index.mbt::permute`：以 `view_strides[d] = in_strides[order[d]]` 建一次
  `strided_offsets(out_shape, view_strides)`，前向 `data[flat] = xdata[offsets[flat]]`、反向
  `gt[offsets[flat]] = g[flat]` 共用同一张表（置换是双射，赋值不会丢值）。
- `ops/index.mbt::narrow`：`offsets = strided_offsets(out_shape, in_strides)`、常量基址
  `base = start * in_strides[d]`，前向读 `xdata[offsets[flat] + base]`、反向写
  `gt[offsets[flat] + base] = g[flat]`；`start/length` 的 Int64 域上界判据与四条拒绝文案未动。
- `ops/gather.mbt::gather`：`dim == rank - 1` 时按 `out_shape[d]` 个连续 flat 索引为 slab：
  slab 内只有 `dim` 坐标变化（`picked * in_strides[d]`），其余坐标偏移 `base` 由前置轴里程表
  每 slab 进位一次；索引校验仍逐元素内联（与旧路径逐字相同）。非末轴走原有除法路径，未改动。
  前向仍一次填 `offsets`、反向复用之，升序 scatter-add 顺序不变。
- `ops/take_rows.mbt::take_rows`：对 `t.shape[1..]` 与 `in_strides[1..]` 建一次
  `strided_offsets`（长度 `row_size`，不是 `n`；`rows == 0` 或 `row_size == 0` 时为空表），
  逐元素 `src = row * in_strides[0] + tail[j]`；`offsets` 前向一次解析、反向复用，越界/标量
  拒绝文案未动。
- 口径记录（实测否决的写法）：① `gather`/`take_rows` 用 `strided_offsets` 算长度 `n` 的整表
  再单趟拷贝（多一趟全量遍历）；② 把 `gather` 逐元素校验抽成跨元素函数调用。两者在
  `cmd/stridedbench` 连续 3 次运行里均落到 0.48–1.04×，不进代码。

## 测试与门禁

新增 `ops/strided_offsets_sprint302_wbtest.mbt` 5 条（测试内自带旧除法路由
`s302_old_offsets` / `s302_old_permute` / `s302_old_narrow` / `s302_old_gather` /
`s302_old_take_rows` 作独立参照；两者都在同一确定性种子下 `backward_with` 后逐位比较叶子梯度）：

1. `s302 strided_offsets equals the division formula across shapes and strides`：20 组
   形状×步长（`[]`、`[1]`、`[7]`、`[3,4]` 四种步长、`[2,3,4]` 四种步长、`[1,4,1,3]` 两种、
   `[4,1,3]` 两种、`[2,0,3]`、`[0]`、`[0,5]`、rank 5 两种）逐项相等。
2. `s302 permute forward, backward and refusals match the division route`：rank 2 swap、
   rank 3 两种形状 × 全 6 种排列、rank 4 含负轴、rank 5、空输出 `[2,0,3]`、rank 0 标量；
   3 条拒绝文案（数量不符/重复轴/坏轴）。
3. `s302 narrow forward, backward and refusals match the division route`：`[2,3,4]` 8 组
   `(dim,start,len)`（含负轴、`len=0`、满幅拷贝）、rank 1 `[7]`、rank 4、右边界空切、
   前导轴空切；4 条拒绝文案（越界/负长度/`start = 2147483647, length = 1` 的 Int64 域
   溢出文案/坏轴）。
4. `s302 gather forward, backward and refusals match the division route`：rank 1；rank 2
   dim0/dim1；rank 3 dim1 与 dim=-3；rank 4 dim=-2；空索引 `[0,4]`；8 条拒绝文案（标量/
   秩不等/非 dim 轴过宽/坏轴/非整数 1.5/越界 3/负数 -1/`inf`）。
5. `s302 take_rows forward, backward and refusals match the division route`：rank 1 重复索引、
   rank 2、rank 3 `[4,3,2]` 与 `[3,2,1]`、rank 4、空索引、零行源 `[0,3]`、零尾元素 `[3,0]`；
   3 条拒绝文案（越界/负数/标量）。

全仓 native `moon test --target native` 1824 → **1829/1829**。
`moon check --deny-warn --target native` 零警告；`ops` 包 517/517。

## 基准（`cmd/stridedbench`，native release，5 轮 × 20 次取最快，连续 3 次，每次 `mismatches=0`）

参照侧在同进程保留旧除法路由（`old_gather` 同样内联逐元素校验，避免不校验的参照），先逐元素
比 `mismatches` 再计时：

| 算子 | 配置 | old ms | new ms | 倍数 |
| --- | --- | --- | --- | --- |
| `permute` | `[512,768]` swap | 5.13–7.72 | 3.69–4.73 | 1.25–1.63× |
| `permute` | `[64,128,96]` → `(2,0,1)` | 11.13–14.56 | 8.33–10.54 | 1.31–1.54× |
| `narrow` | `[512,768]` dim1 start=64 len=512 | 3.31–3.38 | 2.44–3.00 | 1.13–1.36× |
| `narrow` | `[64,128,96]` dim1 start=16 len=80 | 6.74–8.05 | 4.06–4.88 | 1.54–1.66× |
| `gather` | `[512,768]` dim1（末轴 slab） | 4.38–6.00 | 4.04–5.39 | 1.09–1.23× |
| `gather` | `[512,768]` dim0（非末轴，路径未改） | 5.53–6.57 | 5.04–6.42 | 0.86–1.30×（同算法噪声，持平） |
| `gather` | `[64,128,96]` dim2（末轴 slab） | 12.41–13.36 | 7.59–9.51 | 1.31–1.71× |
| `take_rows` | `[2048,256]` rows=512 | 0.80–1.05 | 0.66–0.69 | 1.20–1.52× |
| `take_rows` | `[64,128,96]` rows=32 | 3.13–4.04 | 2.30–3.49 | 1.16–1.46× |

被否决写法（3 次运行范围，均不进代码）：整表 `n` 长度再单趟拷贝 `gather dim1` 0.88–1.02×、
`gather dim0` 0.93–1.04×、`take_rows` 0.88–0.96×；跨元素校验函数调用 `gather dim1`
0.72–0.74×、`dim0` 0.48–0.63×、`dim2` 0.78–0.79×。

## 边界与未动项

- `ops` 公开 API 未变（`strided_offsets` 为私有函数，`ops/pkg.generated.mbti` 无漂移）。
- 拒绝文案、梯度累加顺序、空输出形状、NaN/inf 处理均与 0.1.456 相同。
- 其它仍用逐轴除法的索引/形状算子（`stack` 的 `stack_index`、`pad`、`nonzero`、`topk`、
  `tensor/view.mbt` 的 reshape/broadcast 坐标）不在本版范围，留待后续 Sprint。
