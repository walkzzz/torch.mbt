# S294 — `mse_loss` no-grad 融合快路（0.1.449）

## 问题与方向

`ops/loss.mbt::mse_loss` 此前由原语组合：`sub(pred, target)` 写一张整元素差值表，
`mul(diff, diff)` 再写一张整元素平方表，`sum`/`mean` 最后对平方表做一次 `sum_all`
累加。非建图调用（推理、评估、指标）也要付出两次整张中间分配与三趟遍历。

## 实现

- 新增 `ops/mse_loss_fused.mbt::mse_loss_fused(pred, target, reduction)`：
  - 按升序重算 `diff = dtype.cast_value(pred - target)` 与
    `square = dtype.cast_value(diff * diff)`；
  - `reduction="none"`：平方值写入结果缓冲，形状与 `pred` 相同；
  - `reduction="sum"`：平方值按升序累加到 double 累加器，最后 `cast(total)`；
  - `reduction="mean"`：`cast(total / n.to_double())`；
  - 与组合路径的 `tracked_output` 取整点逐一对应（`sub` 的 cast、`mul` 的 cast、
    `sum_all` 对已 cast 的平方值升序累加、`mean` 除以元素数后一次 cast）。
- `ops/loss.mbt::mse_loss` 在 `check_reduction` 之后分流：仅当无梯度需求
  （`@core.is_grad_enabled()` 为假或 `pred`/`target` 均 `requires_grad=false`）、
  `numel > 0`、`pred.shape == target.shape`、同 dtype/device 且 `dtype.is_float()`
  时走 `mse_loss_fused`；其余（广播形状、dtype/device 不匹配、I32 等非浮点、空张量、
  任何需要建图的调用）原样回退组合路径，检查顺序与错误文案不变。

## 测试与门禁

新增 `ops/mse_loss_fused_sprint294_wbtest.mbt` 5 条（测试内 `s294_old_mse` 保留
组合路径作参照）：

- F32 标量 `[]`、1-D `[5]`、2-D `[3,7]`/`[17,19]`、3-D `[2,4,9]` 与 F64/F16/BF16
  在 `mean`/`sum`/`none` 三种归约下新旧形状、dtype、`requires_grad=false` 与逐元素
  `==`；
- NaN/±Inf/±0 输入：NaN 位置一致，非 NaN 值相等且 `1/x` 符号一致；
- 回退保持：广播 `[2,3]` 对 `[3]` 三种归约逐位一致且形状 `[2,3]`；空张量
  `none` 形状 `[0]`、`sum` 为 0、`mean` 报错文案与旧路径逐字一致且含
  `InvalidArgument`；F32/F64 `DTypeMismatch` 新旧逐字一致；I32 非浮点三种归约
  逐位一致；
- 梯度建图：三种归约下 `pred`/`target` 需梯度时输出 `requires_grad=true`、
  `graph_size > 1`，两者梯度与旧路径逐元素相等；`no_grad` 包裹时返回叶子
  `requires_grad=false`、`graph_size()==1`。

`moon check --deny-warn --target all` 通过；全仓 `moon test --target native` 1776 →
**1781** 全部通过。

## 同进程 A/B

新增 `cmd/mselossbench`，旧组合路径（`@ops.sub` + `@ops.mul` + `@ops.sum`/
`@ops.mean`）留在同进程作参照，先逐元素比较再计时；5 轮 × 20 次取最快，
2026-12-30 本机 native release 连续 3 次运行范围，每次 `mismatches=0`：

| 形状 | reduction | old 组合 ms | new 融合 ms | 倍数 |
| --- | --- | --- | --- | --- |
| `[256,768]` | mean | 2.616–3.387 | 0.695–0.903 | 3.66–3.85× |
| `[1024,1024]` | mean | 13.98–16.40 | 3.946–4.163 | 3.38–4.16× |
| `[4096,512]` | mean | 26.58–29.01 | 7.870–8.395 | 3.38–3.48× |
| `[512,512]` | sum | 3.123–3.960 | 0.926–1.098 | 3.30–3.97× |
| `[256,256]` | none | 0.646–0.752 | 0.225–0.241 | 2.68–3.34× |

收益来自省掉差值表与平方表两次整元素分配及额外遍历；每个取整点与累加顺序与组合
路径一致，因此结果逐位相同。
