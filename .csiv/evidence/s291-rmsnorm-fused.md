# S291 — `RMSNorm` no-grad 融合快路（0.1.446）

## 问题与方向

`nn/rmsnorm.mbt::RMSNorm::apply` 此前纯由原语组合：`mul(x, x) -> mean_dim ->
add_scalar -> sqrt -> div -> mul(weight)`。其中 `mean_dim` 自身是 `sum_dim` +
`div_scalar`，`sqrt(add_scalar(...))` 又各自分配一张中间张量。每次前向因此分配多张
与输入同形的中间缓冲，并对每张走一遍广播索引映射。本版在无梯度需求时为 `RMSNorm`
提供一趟写最终缓冲的融合快路，且与组合路径逐位一致。

## 实现

- 新增 `nn/rmsnorm_fused.mbt` 的 `rmsnorm_fused`：
  1. 按行扫描 `[rows, d]`，每行先从 `0.0` 起按列升序累加
     `square = cast(x[j] * x[j])`（复刻 `mul` 的 `tracked_output` 取整）；
  2. 依次取整 `sum_rounded = cast(sum)`、`mean = cast(sum_rounded / d)`（复刻
     `sum_dim` 取整后除以计数的 `div_scalar`）、`shifted = cast(mean + eps)`；
     `shifted < 0` 转 NaN，否则 `sqrt` 后取整为 `denom`（保留 `sqrt` 负输入 NaN 规则）；
  3. 再逐元素 `normed = cast(x[j] / denom)`、`out = cast(normed * weight[j])` 写入
     原布局缓冲；
  4. 返回 `Tensor::from_buffer(data, input.shape, dtype~, device=input.device)`，为
     无梯度叶子。
- `nn/rmsnorm.mbt::RMSNorm::apply` 在秩与末维校验之后、组合之前分流：仅当
  `!needs_grad && x.dtype.is_float() && self.weight.dtype == x.dtype &&
  self.weight.device == x.device && self.weight.shape == [self.dim]` 时调用融合函数，
  其中 `needs_grad = @core.is_grad_enabled() && (x.requires_grad ||
  self.weight.requires_grad)`。有梯度需求、非浮点、dtype/device 不匹配、任何其它权重
  形状（含 `numel == dim` 的 `[1, dim]`）均回退组合路径，保留原错误顺序、文案与广播
  语义。

## 测试与门禁

新增 `nn/rmsnorm_fused_sprint291_wbtest.mbt` 6 条：

- F32 `[2,3,8]`（`eps=1e-6` 与 `0.0`）及 `[4,7]`，`requires_grad=true` 强制组合路径
  与 `no_grad` 快路逐元素 `==`；
- F64 `[5,7,96]` 与 F16/BF16 `[3,9]` 逐位，快路为叶子（`requires_grad=false`、
  `graph_size()==1`）；
- 秩 1 `[16]`、解码形状 `[1,1,768]`、`d=1` 的 `[4,1]` 与 `[2,2]` 逐位；
- 全零行在 `eps=0` 下 `0/0` 的同位置 NaN 语义，非零行逐位；
- 默认构造的 `RMSNorm::new(4)` 梯度路径保持建图（`graph_size()>1`），backward 后
  `x`/`weight` 梯度非零；
- `[1,4]` 权重形状回退组合广播仍得 `[3,4]` 且与强制组合逐位一致；F64 输入 + F32
  权重保留 `DTypeMismatch`；权重宽度 `[3]` 不匹配保留 `ShapeMismatch`。

`moon check --deny-warn --target all` 通过；全仓 `moon test --target native` 1759 →
**1765** 全部通过。

## 同进程 A/B

新增 `cmd/rmsnormbench`，把旧组合路径保留在同进程作参照；先逐元素比较再计时；5 轮 ×
20 次取最快，2026-12-30 本机 native release 连续 3 次运行范围，每次 `mismatches=0`：

| rows × d | dtype | old 组合 ms | new 快路 ms | 快路倍数 |
| --- | --- | --- | --- | --- |
| `[1,768]` | F32 | 0.0849–0.0916 | 0.00442–0.00456 | 18.6–20.3× |
| `[8,768]` | F32 | 0.788–0.833 | 0.0464–0.0474 | 16.6–17.6× |
| `[64,768]` | F32 | 6.23–6.78 | 0.286–0.303 | 20.5–22.9× |
| `[2,2048]` | F32 | 0.487–0.602 | 0.0228–0.0357 | 16.9–21.4× |

收益来自省掉 `mul`/`sum_dim`/`div_scalar`/`add_scalar`/`sqrt`/`div`/`mul` 的中间
张量分配与多次广播索引遍历；取整与累加顺序不变，梯度路径仍走组合建图。基准只列
F32：`RMSNorm::new` 构造的权重为 F32 且字段不可跨包构造，F64 快路由逐位测试覆盖。
