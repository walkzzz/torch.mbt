# S292 — `apply_rope` no-grad 融合快路（0.1.447）

## 问题与方向

`nn/rope.mbt::apply_rope` 此前纯由原语组合：`rope_table` 用 libm 建两张 `[T, dim]`
F32 张量表并 `reshape` 成广播形状，然后 `mul(x, cos_b)`、`narrow`/`narrow`/
`mul_scalar`/`concat` 旋转半转、`mul(rot, sin_b)`、`add`。每次调用分配两张表与多张
与输入同形的中间张量，并各走一遍广播索引遍历。本版在无梯度需求且输入为 F32 时提供
一趟写最终缓冲的融合快路，且与组合路径逐位一致。

## 实现

- 新增 `nn/rope_fused.mbt` 的 `apply_rope_fused`：
  1. 按 `rope_table` 的同一顺序校验 `offset < 0`，再调用 `rope_theta(dim, base~)`
     （同一文案与顺序）；
  2. 用与 `rope_table` 相同的 `angle = pos * theta[j % half]`、`@math.cos`/
     `@math.sin` 与 `dtype.cast_value`（F32）构建平铺 `cos_t`/`sin_t` 数组；
  3. 按元素一趟写输出：`first = cast(x[k] * cos_t)`、
     `rh = cast(-x[row*dim + j + half])`（`j < half`）或 `x[row*dim + j - half]`，
     `second = cast(rh * sin_t)`、`out = cast(first + second)`，其中
     `t = row % len` 覆盖任意前导轴；
  4. 返回 `Tensor::from_buffer(data, x.shape, dtype~, device=x.device)`，为无梯度叶子。
- `nn/rope.mbt::apply_rope` 在秩校验之后、建表之前分流：仅当
  `!needs_grad && x.dtype == @core.F32`（`needs_grad = @core.is_grad_enabled() &&
  x.requires_grad`）时调用融合函数；有梯度需求保持组合建图，F64/F16/BF16/整型输入
  回退组合路径并保留 `DTypeMismatch` 等原有错误，秩不足、奇数 `dim`、负 `offset`
  仍由同一组检查抛同一文案。

## 测试与门禁

新增 `nn/rope_fused_sprint292_wbtest.mbt` 6 条：

- F32 `[1,2,4]` 在 `offset=0/5`、`base=10000/500000` 下，同进程旧组合路径（测试内
  `s292_old_apply_rope`）与 `no_grad` 快路逐元素 `==`；rank-2 `[9,64]`、rank-4
  `[2,3,5,16]`（`offset=0/7/11`）逐位，快路为叶子（`requires_grad=false`、
  `graph_size()==1`）；
- 解码形状 `[1,4,1,32]`（`offset=0/37`）、最小 `dim=2` 的 `[2,2]` 与 `[1,3,2]` 逐位；
- 特殊值 NaN/±Inf/±0：NaN 位置一致，非 NaN 值相等且 `1/x` 符号一致；
- `T=0` 的 `[2,0,4]` 返回同形空张量叶子；
- `x.requires_grad=true` 时保持建图（`graph_size()>1`），backward 后 `x` 梯度非零；
- 秩不足、奇数 `dim`、负 `offset` 文案不变；F64 输入保留 `DTypeMismatch`。

`moon check --deny-warn --target all` 通过；全仓 `moon test --target native` 1765 →
**1771** 全部通过。

## 同进程 A/B

新增 `cmd/ropebench`，把旧组合路径保留在同进程作参照；先逐元素比较再计时；5 轮 ×
20 次取最快，2026-12-30 本机 native release 连续 3 次运行范围，每次 `mismatches=0`：

| 形状，offset | old 组合 ms | new 快路 ms | 快路倍数 |
| --- | --- | --- | --- |
| `[1,8,64,64]`, 0 | 3.20–3.82 | 0.272–0.405 | 9.44–12.1× |
| `[4,32,128,64]`, 0 | 94.4–94.9 | 8.61–10.46 | 9.02–11.0× |
| `[1,8,1,128]`, 37 | 0.0896–0.103 | 0.0125–0.0128 | 7.01–8.13× |
| `[2,12,32,128]`, 5 | 8.63–9.55 | 0.683–0.936 | 9.35–13.4× |

收益来自省掉两张张量表、`reshape` 广播视图、两次 `narrow` 拷贝、`mul_scalar`、
`concat` 与三次整张量 `mul`/`mul`/`add` 分配；表值与取整顺序不变，梯度路径仍走组合
建图。基准只覆盖 F32：表固定为 F32，其它 dtype 在组合路径即被 `DTypeMismatch` 拒绝。
