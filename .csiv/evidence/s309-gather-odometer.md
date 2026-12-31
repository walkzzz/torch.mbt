# S309 — `gather` 非末轴分支改全秩坐标里程表（0.1.464）

日期：2026-12-31
线：src
基版本：0.1.463（tag `v0.1.463` → `39eb68c`，并行线 S308 `ops.tril` / `ops.triu`；其后 `9b78994` 为并行线台账提交）
占号提交：`2168566`（`chore(release): claim 0.1.464 (src line)`，已推送）

## 动机与范围

0.1.455–0.1.457（广播族、`strided_offsets` 与末轴 slab）、0.1.459（`pad`）、0.1.460（`stack` / `index_select` / `topk` / `permute_data`）、0.1.462（`nonzero` 两趟）之后，`ops` 与 `tensor` 生产代码里仍在逐元素逐轴做 `flat / out_stride % out_dim` 的只剩 `ops/gather.mbt::gather` 的非末轴分支（`dim != rank - 1`）。S302 的记录把这条分支写作「路径未改，基准实测持平」——那是拿同一条未改的路由与自身参照比，并没有测过里程表版本。本版补上真实改动与真实 A/B。

旧写法（`dim != rank - 1`）：

```moonbit
for flat in 0..<n {
  let mut src = 0
  let mut picked = 0
  for k in 0..<rank {
    let coord = flat / out_strides[k] % out_shape[k]
    if k == d {
      ... 校验 selector[flat] ...
      picked = raw.to_int()
    } else {
      src = src + coord * in_strides[k]
    }
  }
  offsets[flat] = src + picked * dim_stride
  data[flat] = t.data[offsets[flat]]
}
```

新写法：`walk_coords = Array::make(rank, 0)`，`base` 维护除 `dim` 外所有轴的源偏移贡献；每处理完一个 `flat` 后进位：

- `k != d` 前进：`walk_coords[k] = next; base += in_strides[k]`；
- `k != d` 回绕：`walk_coords[k] = 0; base -= (out_shape[k] - 1) * in_strides[k]`，向左进位；
- `k == d` 前进/回绕都不动 `base`（该轴偏移完全来自 `selector[flat] * dim_stride`）。

不变量（均保持）：输出形状 `indices.shape`、dtype/device 跟随 `t`；`offsets` 一次解析、反向复用并升序 scatter-add（重复下标累加）；负 `dim` 解析；零长索引或零长输入轴（`n == 0` 不进循环、`[0, …]` 形状）；全部拒绝文案（`gather needs at least one axis` / 秩不等 / 非 `dim` 轴过宽 / 坏轴 / 非整数 / `Double` 域越界含 `inf` / 零长 `dim`）；多条非法下标同时存在时，校验随 `flat` 升序，仍报行主序第一个出错元素。公开签名不变。

范围外（本轮不改）：末轴 slab 路径（`d == rank - 1`，0.1.457 已改）；`ops/util.mbt::coords_of` 是公开单点工具函数，不属热循环。

## 实现后结构要点

- 删除每元素轴循环、`out_strides` 与 `k == d` 的逐元素分支判定；校验仍逐元素内联（S302 实测抽成跨元素函数调用会倒退）。
- `base` 只在 `k != d` 的进位/回绕时增减，回绕减 `(out_shape[k] - 1) * in_strides[k]` 等价于把该轴贡献从 `(dim - 1) * stride` 归零。
- 进位循环 `while k >= 0` 与末轴 slab 分支的前置轴里程表同一写法；`flat = flat + 1; if flat < n { … }` 避免最后一次无意义进位。

## 测试

新增 2 条（`ops/gather_odometer_sprint309_wbtest.mbt`，`ops` 包 604 → 606）：

- 旧路由参照 `s309_old_gather`（与改动前 `gather` 非末轴逐轴除法实现同字面量，连校验与文案一并保留）。
- `gather non-last-axis odometer matches the division route across ranks`：rank 1 `[6]` dim0；rank 2 `[3,4]` dim0 宽索引 `[5,4]` / 窄索引 `[2,3]`；rank 3 `[2,3,4]` dim0 / dim1 / dim-3；rank 4 `[2,2,3,2]` dim0 / dim1 / dim2 / dim-4；rank 5 `[2,2,2,2,2]` dim0 / dim2（进位穿过四级前导轴）；size-1 轴 `[1,4,1,3]` dim0 / dim1 / dim2；重复下标 `[3,4]` dim0；空索引 `[0,4]` dim0/dim1 与零长输入轴 `[2,0,3]` dim0/dim1。每项比较输出 shape、dtype、前向数据（逐位）与共享种子下的叶子梯度（逐位）。
- `gather odometer reports hand-computed row-major positions and keeps refusal order`：手算 `[2,2,2]` dim1（索引 `[2,1,2]`）→ `[3,2,5,8]`；`[3,2]` dim0（索引 `[4,2]`）→ `[5,2,3,4,1,4,5,4]`（前导坐标完全来自 selector）；`[2,2,2]` dim1 含回绕进位（索引 `[2,2,2]`）→ `[1,4,3,2,7,6,5,8]`；非法下标同时出现在 flat 5（-1）与 flat 9（2.5）时报 `gather index -1 outside [0, 3) on axis 1`；仅 flat 9 非法时报 `gather index 2.5 is not an integer`；标量/秩/过宽/坏轴/零长 `dim` 文案不变。

运行证据（本机 native，2026-12-31）：

- `moon fmt` / `moon check --deny-warn --target native`：干净。
- `moon test --target native -p ops`：606/606。
- `moon test --target native` 全仓：**1862/1862**（0.1.463 后 1860，本轮 +2）。

## 基准（`cmd/gatherbench`，同进程 A/B）

`moon build --target native --release cmd/gatherbench` 后连续运行 3 次（5 轮 × 20 次取最快），每次九组配置全部 `mismatches=0`。旧路由保留在本进程为 `old_gather`（逐元素逐轴除法，含内联索引校验，不是免校验的稻草人）；每组先逐元素比前向值再计时。

| 配置 | old ms（3 次范围） | new ms（3 次范围） | 倍数范围 |
| --- | --- | --- | --- |
| `gather [512,768] dim0` | 5.09–5.67 | 4.06–4.52 | 1.25–1.37× |
| `gather [512,768] dim0 idx[256,384]` | 1.19–1.31 | 0.97–1.15 | 1.14–1.22× |
| `gather [1024,1024] dim0` | 13.04–15.45 | 10.22–12.70 | 1.21–1.42× |
| `gather [64,128,96] dim0` | 13.51–16.08 | 9.15–11.85 | 1.36–1.48× |
| `gather [64,128,96] dim1` | 10.61–13.44 | 7.92–8.90 | 1.34–1.51× |
| `gather [32,64,128,96] dim1` | 585.68–714.74 | 342.20–397.78 | 1.47–1.88× |
| `gather [32,64,128,96] dim2` | 422.10–474.50 | 251.40–325.66 | 1.43–1.68× |
| `gather [16,32,32,16] dim0` | 5.15–6.67 | 2.78–4.16 | 1.60–2.00× |
| `gather [8,8,8,8,8] dim2` | 0.56–0.65 | 0.33–0.37 | 1.71–1.81× |

结论与诚实口径：

- 九组配置全部落在 1.14–2.00×，每次运行九组 `mismatches=0`；收益来自去掉每元素 `rank` 次除法/取模与逐轴 `k == d` 判定。
- 秩越高倍数越高：rank 5 `[8,8,8,8,8]` dim2 为 1.71–1.81×，rank 4 `[16,32,32,16]` dim0 为 1.60–2.00×；rank 2 `[512,768]` dim0 为 1.25–1.37×。
- 输出规模最小的一组（`idx[256,384]`，9.8 万元素）绝对时间约 1 ms，固定分配开销占比高，倍数最低（1.14–1.22×），不宣称与大盘持平。
- `[32,64,128,96]` 两组单次调用本身数百毫秒（2560 万元素），三次运行波动可见（dim1 1.47–1.88×）；只报三次实测范围，不取单次最好值作结论。

## 事实核对

- 所有张量在 V0.1 均物化，`strides` 始终等于 `contiguous_strides(shape)`；里程表按 `in_strides` 逐轴步进，跨步写法保留。
- 0.1.463 由并行线（S308 `tril` / `triu`）发布，本版本拉取 `origin/main` 后 `docs/release-tags.md` 的 next 已为 `0.1.464`；占号 `2168566` 已推送。
- 发布链：本地门禁 → `v0.1.464` tag → 原子 push → CI / Release / mooncakes 注册表核验（见回填）。

## 发布回填

- 本地门禁：`pwsh -NoProfile -File scripts\quality_gate.ps1 -QualityOnly` 首跑 36/37，失败 `node scripts/check_errors.mjs`：新基准 `cmd/gatherbench/main.mbt` 的旧路由文案（「is not an integer」「gather index」）与新测试 `ops/gather_odometer_sprint309_wbtest.mbt` 重放的拒绝文案（「gather needs at least one axis」「must equal data rank」「, wider than the data's」）未登记来源；修复提交 `58c9232`（`docs(errors): register S309 gather test and bench sources`，`docs/errors.md` 补来源与「gather index」登记行），二跑 **37/37 ALL GATES PASSED**。
- 提交：占号 `2168566`（`chore(release): claim 0.1.464 (src line)`）；实现 + bump + 文档 `0a14aad`（`perf(ops): replace per-axis divisions in gather's non-last-axis route with a full-rank odometer (0.1.464)`，18 files changed 874 insertions 44 deletions）；错误登记 `58c9232`；tag `v0.1.464` → `58c9232`，`git push --atomic origin main refs/tags/v0.1.464` 成功（`2168566..58c9232`）。
- CI run `52903660895`：9/9 success（Quality gates (fmt / check / mbti / release-ready)、mtest external suite (ubuntu, native)、Bench + memory probe (ubuntu)、Coverage gate (native)、Test ubuntu debug/release、Local mirror (windows)、Test windows debug/release）。
- Release run `52903661389`：4/4 success（Verify release candidate、GitHub Release、Publish to mooncakes.io、Install the published module）。
- mooncakes 注册表 `https://mooncakes.io/api/v0/modules/walkzzz/torch`：`latest_version=0.1.464`、`build_status=success`（先 queued，约 40 秒后 success）。
- 证据回填提交：`docs(csiv): S309 backfill CI, Release and registry results for 0.1.464`（本段所在提交，已推 origin/main）。
