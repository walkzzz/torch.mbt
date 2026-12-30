# S290 — `BatchNorm2d` eval no-grad 融合快路（0.1.445）

## 问题与方向

`BatchNorm2d::apply` 的 eval 分支此前纯由原语组合：将 `running_mean`、`running_var`、
`gamma`、`beta` reshape 成 `[1, C, 1, 1]` 后依次执行
`sub -> add_scalar -> sqrt -> div -> mul -> add`。每次 eval 前向分配 6 张与输入同形的
中间张量并各走一次广播索引映射。本版在无梯度需求时为 eval 分支提供一趟写最终缓冲的
融合快路，且与组合路径逐位一致。

## 实现

- 新增 `nn/batch_norm_eval_fused.mbt` 的 `batch_norm_eval_fused`：
  1. 每个通道先算 `shifted = cast(running_var[c] + eps)`，`shifted < 0` 转 NaN 否则开方，
     再取整得到 `denom[c]`；
  2. 按 `(ci, ni, i)` 顺序逐个元素依次取整 `centered = cast(x - running_mean[c])`、
     `normed = cast(centered / denom[c])`、`scaled = cast(normed * gamma[c])`、
     `out = cast(scaled + beta[c])` 写入原布局缓冲；
  3. 返回 `Tensor::from_buffer(data, input.shape, dtype~, device=input.device)`，为无梯度
     叶子。
- `nn/norm.mbt::BatchNorm2d::apply` eval 分支在组合前分流：仅当
  `!needs_grad && x.dtype.is_float() && x.numel() > 0 && shapes_ok && meta_ok` 时调用
  融合函数，其中 `needs_grad` 覆盖 `x`/`gamma`/`beta`/`running_mean`/`running_var`
  五者的 `requires_grad` 与 `@core.is_grad_enabled()`，`shapes_ok` 要求四者
  `numel == C`，`meta_ok` 要求四者与输入同 dtype/device。其余情况（训练模式、需建图、
  空输入、非浮点、dtype/device/通道数不匹配）回退组合路径，保留原错误顺序与文案。

## 测试与门禁

新增 `nn/batch_norm_eval_fused_sprint290_wbtest.mbt` 6 条：

- F32 `[2,3,4,4]`，`eps=1e-5` 与 `eps=0.0`，`requires_grad=true` 强制组合路径与
  `no_grad` 快路逐元素 `==`；
- F64 `[2,4,3,5]` 与 F16/BF16 `[1,4,2,3]` 逐位；
- 负方差（`running_var=-4`、`eps=0`）下快路与组合路径同位置为 NaN；
- 无梯度调用返回叶子（`requires_grad=false`、`graph_size()==1`）；
- 梯度 eval 路径保持建图（`graph_size()>1`），backward 后 `x`/`gamma`/`beta` 梯度非零；
- 空批 `[2,3,0,4]` 返回同形空张量；F64 输入 + F32 参数保留 `DTypeMismatch`；通道数
  不匹配保留 `ShapeMismatch`。

`moon check --deny-warn --target native` / `--target all` 通过；全仓
`moon test --target native` 1753 → **1759** 全部通过。

## 同进程 A/B

新增 `cmd/batchnormbench`，把旧组合 eval 路径保留在同进程作参照；先逐元素比较再计时；
5 轮 × 20 次取最快，2026-12-30 本机 native release 连续 3 次运行范围，每次
`mismatches=0`：

| 形状 | old 组合 ms | new 快路 ms | 快路倍数 |
| --- | --- | --- | --- |
| `[2,8,16,16]` F32 | 0.528–0.583 | 0.0212–0.0322 | 18.1–24.9× |
| `[4,32,8,8]` F32 | 1.107–1.140 | 0.0497–0.0510 | 22.1–22.3× |
| `[2,16,32,32]` F32 | 4.177–4.291 | 0.178–0.180 | 23.5–23.9× |
| `[8,64,4,4]` F32 | 1.098–1.140 | 0.0613–0.0649 | 17.0–18.6× |

收益来自省掉 6 张同形中间张量分配与 6 次广播索引遍历；取整顺序不变，训练路径与需梯度
调用仍走组合建图。
