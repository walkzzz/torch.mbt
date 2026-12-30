# S288 — `layer_norm` no-grad 融合快路（0.1.443）

## 问题与方向

`ops.layer_norm` 此前纯由原语组合：`reshape -> mean_dim -> sub -> mul -> mean_dim ->
add_scalar -> sqrt -> div -> mul -> add -> reshape`。每次调用分配多个与输入/行同形的中间
张量，逐 token 解码每层每步都会调用，是固定开销。本版在无梯度需求时为常规 affine 形状
(`[d]` 或 `[1,d]`) 提供逐行一趟写入最终缓冲的融合快路，且与组合路径逐位一致。

## 实现

- 新增 `ops/norm_fused.mbt` 的 `layer_norm_fused(input, gamma, beta, eps, rows, d)`：
  对每一行：
  1. 从 `0.0` 起按列升序累加输入，整块取整一次（对应 `sum_dim` 的
     `tracked_output`），`/ d` 后再取整得到 `mu`；
  2. 逐列 `cast(x - mu)` 存为中心化值；逐列 `cast(centered * centered)` 并从 `0.0`
     升序累加，整块取整后 `/ d` 取整得到 `variance`；
  3. `cast(variance + eps)`、`sqrt`（保留负数输入转 NaN 的原语规则）后再取整；
  4. 逐列 `cast(centered / denom) * gamma -> cast`、`+ beta -> cast` 写回最终缓冲。
  返回 `Tensor::from_buffer(data, input.shape, dtype~, device=input.device)`，为无梯度叶子。

- `ops/norm.mbt` 在既有 `eps`、rank、`gamma.numel() == d && beta.numel() == d` 检查后
  分流：

  ```moonbit
  let needs_grad = @core.is_grad_enabled() &&
    (input.requires_grad || gamma.requires_grad || beta.requires_grad)
  if d > 0 && !needs_grad && input.dtype.is_float() &&
     gamma.dtype == input.dtype && beta.dtype == input.dtype &&
     gamma.device == input.device && beta.device == input.device &&
     (gamma.shape == [d] || gamma.shape == [1, d]) &&
     (beta.shape == [d] || beta.shape == [1, d]) {
    return layer_norm_fused(input, gamma, beta, eps, input.numel() / d, d)
  }
  ```

  其余情况（需梯度、非浮点、dtype/device 不匹配、其他广播形状、`d == 0`）走原组合
  路径，因而错误顺序、文案与广播语义不变。

## 新增用例（`ops/norm_fused_sprint288_wbtest.mbt`，7 条）

helper `s288_compare` 对 `input` 设 `requires_grad=true` 强制组合路径与 `no_grad` 快路
逐元素 `==` 对拍，并断言快路 shape 相同、`requires_grad=false`、`graph_size()==1`。

1. F32 `[2,3,8]`，affine 形状 `[d]/[d]`、`[1,d]/[d]`、`[d]/[1,d]`（含 `eps=1e-6`）。
2. F64 `[5,7,96]`。
3. F32 解码形状 `[1,1,768]`（gamma `[1,768]`，beta `[768]`）。
4. F16 与 BF16 `[3,9]`。
5. `d=1` 形状 `[2,1]` 逐位；`[0,5]` 空批返回空张量且为叶子。
6. 梯度：`input/gamma/beta` 均 `requires_grad=true`，输出 `requires_grad=true`、
   `graph_size()>1`，backward 后三者梯度非零。
7. 非快路 `[d,1]` affine 形状：验证回退组合路径仍按广播得到正确数值（容差 1e-4）。

## 验证

- 定向测试 7/7；`moon test -p ops` 534/534；全仓 `moon test --target native` 1747/1747
  （1740 → 1747）。
- `moon fmt`、`moon check --deny-warn --target native` 与 `--target all` 通过。

## 同进程 A/B（`cmd/layernormbench`）

`old_layer_norm` 在同进程内保留原语组合路径；同输入先逐元素比较再计时。5 轮 × 20 次取
最快，连续 3 次运行范围，每次 `mismatches=0`：

| rows × d | dtype | old ms | new ms | 倍数 |
| --- | --- | --- | --- | --- |
| 1 × 768 | F32 | 0.221–0.250 | 0.00826–0.00879 | 26.8–28.4× |
| 8 × 768 | F32 | 1.977–2.068 | 0.0592–0.0620 | 32.7–34.9× |
| 64 × 768 | F32 | 14.494–15.895 | 0.508–0.607 | 23.9–31.3× |
| 8 × 768 | F64 | 1.939–2.313 | 0.0700–0.0999 | 20.9–27.7× |

结论限于本机 native release、无梯度且 affine 形状为 `[d]` 或 `[1,d]` 的调用；训练路径
仍走组合建图，绝对耗时随机器变化。
