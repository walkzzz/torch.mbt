# S314 — `sum_dim` / `norm` 逐元素坐标映射改输出偏移里程表（0.1.468）

日期：2026-12-31
线：src
基版本：0.1.467（S313 4-D 注意力掩码按 KV 组共享）；开工前 `origin/main` 为 `a589ff8`（S313 回填），
`git pull --ff-only` 后为 `57bfc10`。
占号提交：`57bfc10`（`chore(release): claim 0.1.468 (src line)`，已推送；`docs/release-tags.md` 当时
`next=0.1.469`、claimed=`0.1.468`）。

## 动机与范围

0.1.455–0.465 的里程表系列之后，`ops/reduce.mbt::sum_dim` 与 `ops/norm_p.mbt::norm`
仍对每个输入元素调用 `coords_of(flat, shape, strides)`：每个元素分配一个 `rank` 长的
`Array[Int32]`，每条轴做一次除法与取模（`flat / strides[d] % shape[d]`），再按 `keepdim`
与否把坐标乘 `out_strides` 加权求和得到输出槽位 `o`。这是归约线上剩余的两处生产热点
（`softmax` / `layer_norm` / `clip_grad_norm` 等下游归约都经过它们）。

`Tensor.strides` 恒为 `contiguous_strides(shape)`、`data` 恒连续（`tensor/tensor.mbt` 顶部约定），
所以旧映射恒等于标准行主序的行槽位，可以用增量维护替代逐元素重算。范围限定这两处前向
映射；`norm` 的 `nan_row` / `share` / 并列两遍统计与反向闭包逻辑不动。公开签名未变。

## 实现口径

- `ops/reduce.mbt::sum_dim`：新增 `ranks = t.shape.length()`、`delta : Array[Int32]` 长度 `rank`
  （`delta[k] = 0` 当 `k == d`，否则 `out_strides[ok]`，`ok = if keepdim { k } else if k < d { k } else { k - 1 }`）、
  全零 `coords : Array[Int32]` 长度 `rank` 与 `let mut o = 0`；循环内 `out_map[flat] = o`、
  `data[o] = data[o] + t.data[flat]`，`flat += 1` 后若 `flat < n` 进位：从 `k = rank - 1` 起
  若 `coords[k] + 1 == t.shape[k]` 则 `coords[k] = 0; o -= (t.shape[k] - 1) * delta[k]; k -= 1`，
  否则 `coords[k] = coords[k] + 1; o += delta[k]; break`。反向闭包仍用 `out_map`。
- `ops/norm_p.mbt::norm`：同一张 `delta` / `coords` / `o` 里程表，循环内 `out_map[flat] = o`
  后读 `let x = t.data[flat]` 并累加 `ax` / `x * x` / `pow_kernel(ax, p)`（`p = inf` 取最大）；
  后续逐槽 sqrt/`pow_kernel(..., 1/p)`/NaN 行写回、`p = inf` 两遍 `ties` / `share` 与反向闭包
  原样保留。`out_strides` 与 `rank = t.shape.length()` 在函数内补算。
- 逐位等价理由：每个输入元素的 `o` 与旧 `sum coords[di] * out_strides[od]` 是同一整数；
  输出累加仍按 `flat` 升序，所以浮点加法顺序不变。

## 判据（新增 `ops/reduce_odometer_sprint314_wbtest.mbt`，3 条）

| 用例 | 内容 | 结果 |
|---|---|---|
| `sum_dim` 全轴逐位对拍 + 梯度 | 形状 `[5]`、`[3,4]`、`[2,3,4]`、`[2,3,2,4]`、`[2,2,3,2,2]`、`[1,3,1,4]`、`[3,0,4]`、`[0]`、`[2,0]` 的全部合法轴 × `keepdim` 真假：输出与保留的 `coords_of` 旧映射参考逐位相等（含空张量）；`n > 0` 时用非均匀权重 `w[i] = (i % 5) * 0.5 - 1` 做 `sum(mul(out, w)).backward()`，叶子梯度 `g[flat] == w[out_map[flat]]` | 通过 |
| `norm` 全 `p` / 轴 / 数据逐位对拍 | 形状 `[3,4]`、`[2,3,4]`、`[1,5]` × 4 种数据（一般值 / 中间位置 NaN / 每 4 个位置一个 0 造全零行 / 绝对值只有 `2.0` 与 `0.5` 造 `p = inf` 并列）× 全部轴 × `keepdim` 真假 × `p ∈ {1, 2, 3, inf}`：前向 `data` 与带权梯度（`gw[o] = 0.75 + 0.5 * (o % 3)`）同 `s314_old_norm_ref`（`coords_of` 旧映射 + 同一套 NaN/全零/并列规则）逐位相同，NaN 按两边都是 NaN 计相同；共 3 形状 7 个轴 × 4 数据 × 2 keepdim × 4 个 p = 224 组 | 通过 |
| 手写行主序钉桩 | `[2,3,4]` 归约 `dim = 1`：三重手写循环算每个 `(i, j)` 行槽的 `sum` 与 L2 `norm`，与 `sum_dim` / `norm` 的 keepdim=false `[2,4]` 逐位相等；keepdim=true `[2,1,4]` 的 8 个槽值与 `[2,4]` 展平值逐位相等 | 通过 |

测试数：`ops` 617 → **620**（+3）；全仓 native 1873 → **1876**（本轮 +3）。
`moon check --deny-warn --target native` 通过。

## 定向破坏（2 处 2 杀）

| 编号 | 改法 | 结果 |
|---|---|---|
| M1 | `ops/reduce.mbt::sum_dim` 的 `delta[k] = out_strides[ok]` → `delta[k] = 1` | 2 条红（`ops` 620 中 618 过 2 败；手写行主序对拍 `3 != 2.5` 等） |
| M2 | `ops/norm_p.mbt::norm` 的 `delta[k] = out_strides[ok]` → `delta[k] = 1` | 2 条红（`4.06201920231798 != 3.0413812651491097` 等） |

破坏后均以脚本原样写回（字节级恢复），复跑 `ops` 620/620 绿。

## 性能 A/B（`cmd/reducebench`）

同进程保留 `coords_of` 旧路由作参照，输入 F64（两个版本都经过相同 `tracked_output`；F64 避免
F32 结果取整干扰 `mismatches` 比较），先比 `mismatches` 再计时；5 轮 × 10 次取最快，2026-12-31
本机 native release 连续 3 次，8 组配置每次 `mismatches = 0`：

- `sum_dim` 加速 19.80–33.36×；`norm(p=2)` 加速 14.07–20.46×。
- `[512,768] dim=1 keepdim=false`：`sum_dim` old 34.73–36.11 ms → new 1.55–1.71 ms（20.33–23.26×）；
  `norm(p=2)` old 33.30–37.61 ms → new 2.23–2.63 ms（14.23–15.52×）。
- `[32,256,768] dim=2`：`sum_dim` 565.47–715.55 → 24.30–28.93 ms（23.27–25.03×）；
  `norm` 569.73–814.19 → 35.46–52.62 ms（14.07–16.07×）。
- 完整 8 行区间表见 `docs/benchmarks.md` 的 `sum_dim` / `norm` 输出槽位改输出偏移里程表（0.1.468）段。

## 未覆盖 / 边界

- 只改了 `sum_dim` 与 `norm` 的前向逐元素映射；`mean_dim` 经由 `sum_dim` 自动受益，未单独计时。
- `coords_of` 仍保留为 `ops/util.mbt` 公开函数（`cmd/*bench` 与测试作参照使用），不在本版删除。
- 反向闭包未改，其复杂度不在本次 A/B 中；本版不宣称反向提速。
- 只测 F64 输入；F32 输入两侧都会在 `tracked_output` 里做同样的 `cast_value`，映射逻辑相同，
  未单独构造 F32 对拍用例。

## 发布核验

- 占号：`57bfc10` `chore(release): claim 0.1.468 (src line)`（`claim_version.mjs claim 0.1.468 --line src` 成功并推送；该提交 CI `52937812952` success）。
- 实现 + bump + 文档：`e29d86f` `feat(ops): replace per-element coords_of with output-offset odometer in sum_dim and norm (0.1.468)`；tag `v0.1.468` → `e29d86f`；`git push --atomic origin main refs/tags/v0.1.468` 成功（`57bfc10..e29d86f`）。
- 本地门禁：`pwsh -NoProfile -File scripts\quality_gate.ps1 -QualityOnly` → `passed steps: 37 / 37`、`ALL GATES PASSED`（`check_errors`、`check_roadmap_versions`、`check_readme_sync` 预检均 `ok=true`）。
- CI run `52942153674`（head `e29d86f`）：`completed/success`，9 job 全绿（9/9）。
- Release run `52942153685`（tag `v0.1.468`）：`completed/success`，Verify release candidate / GitHub Release / Publish to mooncakes.io / Install the published module 4/4 success。
- mooncakes 注册表 `https://mooncakes.io/api/v0/modules/walkzzz/torch`：`latest_version=0.1.468`、`build_status=success`。
- bump 变更文件：`moon.mod`、`testing/moon.mod`、`torch.mbt`、`README.mbt.md`、`docs/usage.md`（`bump_version.mjs 0.1.468`）+ `moon info` 刷新的 `pkg.generated.mbti`（仅 VERSION 行）+ `check_readme_sync.mjs --fix` 同步的 `README.md`；`claim_version.mjs release 0.1.468 0.1.469 --line src` 输出 `ok=true`，`docs/release-tags.md` next 推进到 `0.1.469`、claimed 清回 `—`。
