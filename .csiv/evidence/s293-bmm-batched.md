# S293 — `bmm` 交给批量 `matmul` 内核（0.1.448）

## 问题与方向

`ops/bmm.mbt` 此前逐批组合：每批 `narrow(a, 0, i, 1).reshape([M, K])` 与
`narrow(b, 0, i, 1).reshape([K, N])` 得到切片，调用秩 2 `matmul`，最后
`stack(parts, dim=0)` 复制回 `[B, M, N]`。`ops.matmul` 的批量路径已经存在并复用
同一组内核（`M == 1` 与 `M <= 64` 走 `matvec_into`，`M > 64` 用转置暂存 +
`matmul_kernel_into`），一次分配输出缓冲。本版把 `bmm` 的验证与计算分开：保留自身
约定检查，计算直接转交 `matmul(a, b)`。

## 实现

- `ops/bmm.mbt` 仍按原顺序检查：
  1. `a.rank() != 3 || b.rank() != 3` → `ShapeMismatch("bmm expects [B, M, K] and [B, K, N], got ...")`；
  2. 批维不等 → `ShapeMismatch("bmm batch sizes differ: ...")`；
  3. 内维不等 → `ShapeMismatch("bmm inner dimensions differ: ...")`；
  4. 批维为 0 → `InvalidArgument("bmm needs at least one batch entry")`。
- 通过后 `return matmul(a, b)`：输出形状 `[B, M, N]`、每批内核与累加顺序与旧路径
  相同，去掉 `narrow`/`reshape`/`stack` 的输入输出拷贝；反向由 `matmul` 的批量反向
  逐批计算同样的 `dA_b = G_b @ B_bᵀ` 与 `dB_b = A_bᵀ @ G_b`。

## 测试与门禁

新增 `ops/bmm_batched_sprint293_wbtest.mbt` 5 条（测试内保留旧组合路径
`s293_old_bmm` 作参照）：

- 三条内核分支新旧逐元素 `==`：`M == 1`（`[3,1,8] @ [3,8,5]`）、`M <= 64`
  （`[3,5,7] @ [3,7,4]`）、`M > 64`（`[2,70,8] @ [2,8,6]`、
  `[3,65,70] @ [3,70,5]`）；
- F64 `[2,4,6]`、F16/BF16 `[2,3,4] @ [2,4,5]`，以及批 1、`K=1`、`N=1`、
  `M=64/65` 分界形状逐位一致；
- 批量反向：`a`/`b` 均需梯度时输出 `graph_size > 1`，`a.grad`/`b.grad` 与旧路径
  逐元素相等；`no_grad` 调用为叶子（`requires_grad=false`、`graph_size()==1`）；
- NaN/±Inf/±0 输入：NaN 位置一致，非 NaN 值相等且 `1/x` 符号一致；
- 拒绝保持：秩不足文案含完整形状、批维/内维 `ShapeMismatch`、空批精确等于
  `InvalidArgument: bmm needs at least one batch entry`，`DTypeMismatch` 新旧逐字一致。

`moon check --deny-warn --target all` 通过；全仓 `moon test --target native` 1771 →
**1776** 全部通过。

## 同进程 A/B

新增 `cmd/bmmbench`，旧组合路径 old_bmm 留在同进程作参照（`@ops.narrow` +
`@ops.matmul` + `@ops.stack`），先逐元素比较再计时；5 轮 × 20 次取最快，2026-12-30
本机 native release 连续 3 次运行范围，每次 `mismatches=0`：

| 形状 A @ B | old 组合 ms | new 批量 ms | 倍数 |
| --- | --- | --- | --- |
| `[4,32,64] @ [4,64,32]` | 0.534–0.797 | 0.0762–0.136 | 5.85–7.01× |
| `[8,65,64] @ [8,64,64]` | 4.256–4.366 | 0.801–1.022 | 4.19–5.31× |
| `[16,1,256] @ [16,256,256]` | 15.81–16.56 | 0.351–0.392 | 40.4–45.3× |
| `[2,128,128] @ [2,128,128]` | 4.391–4.906 | 1.550–1.845 | 2.66–2.83× |

收益来自省掉每批 `narrow` 切片拷贝、`reshape` 与 `stack` 回叠，以及一次写进最终
缓冲；每批内核与累加顺序不变，结果逐位一致，反向走 `matmul` 的批量反向。
