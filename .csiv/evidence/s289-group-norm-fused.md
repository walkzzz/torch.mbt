# S289 — `group_norm` no-grad 融合快路（0.1.444）

## 问题与方向

`ops.group_norm` 此前纯由原语组合：`reshape -> mean_dim -> sub -> mul -> mean_dim ->
add_scalar -> sqrt -> div -> reshape`，再按可选 `gamma`/`beta` reshape 广播做
`mul`/`add`。每次调用分配多块中间张量。本版在无梯度需求时为常规 group_norm 提供逐行
一趟写最终缓冲的快路，且与组合路径逐位一致。

## 实现

- 新增 `ops/group_norm_fused.mbt` 的 `group_norm_fused(input, gamma?, beta?, eps, rows,
  num_groups, cg, rest)`：对每一归一化行 `[width = cg * rest]`：
  1. 从 `0.0` 起按行内升序累加输入，整块取整一次（`sum_dim` 的 `tracked_output`），
     `/ width` 后再取整得到 `mu`；
  2. 逐元素 `cast(x - mu)` 存为中心化值；逐元素 `cast(centered * centered)` 并从 `0.0`
     升序累加，整块取整后 `/ width` 取整得到 `variance`；
  3. `cast(variance + eps)`、`sqrt`（负数转 NaN 的原语规则）后取整得到 `denom`；
  4. 按行所属 group 计算通道基址 `group_base = row % num_groups * cg`，对每个局部通道
     `lc`（通道 `ch = group_base + lc`）和 `rest` 内偏移逐元素计算
     `cast(centered / denom)`，有 `gamma` 时再 `cast(normed * gamma[ch])`，有 `beta`
     时再 `cast(scaled + beta[ch])`，写入原布局缓冲对应位置。
  返回 `Tensor::from_buffer(data, input.shape, dtype~, device=input.device)`，为无梯度
  叶子。

- `ops/norm.mbt` 在既有 `C % num_groups == 0`、`num_groups > 0`、affine `numel == C`
  检查与 `cg * rest == 0` 空集拒绝之后分流：

  ```moonbit
  let gamma_requires = match gamma { Some(g) => g.requires_grad; None => false }
  let beta_requires = match beta { Some(b) => b.requires_grad; None => false }
  let needs_grad = @core.is_grad_enabled() &&
    (input.requires_grad || gamma_requires || beta_requires)
  let gamma_ok = match gamma {
    Some(g) => g.dtype == input.dtype && g.device == input.device
    None => true
  }
  let beta_ok = match beta {
    Some(b) => b.dtype == input.dtype && b.device == input.device
    None => true
  }
  if !needs_grad && input.dtype.is_float() && gamma_ok && beta_ok {
    return group_norm_fused(input, gamma, beta, eps, n * num_groups,
      num_groups, cg, rest)
  }
  ```

  affine 形状不限：组合路径本来按 `numel == C` reshape 到 `[1,C,1,...]`，融合路等价于
  按通道下标读取 `data[ch]`。需梯度、非浮点、dtype/device 不匹配回退组合，保持错误顺序
  与文案。

## 新增用例（`ops/group_norm_fused_sprint289_wbtest.mbt`，6 条）

helper `s289_compare` 对 `input` 设 `requires_grad=true` 强制组合路径与 `no_grad` 快路
逐元素 `==` 对拍，并断言快路 shape 相同、`requires_grad=false`、`graph_size()==1`。

1. F32 `[2,4]` G=2，`gamma`/`beta` 四种有/无组合。
2. rank-3 `[2,6,5]` G=3 与 rank-4 `[1,8,3,4]` G=4；affine 形状 `[2,4]`/`[4,2]` 亦逐位。
3. F64 `[2,4,7]` G=2 逐位。
4. 单元素分组 `[2,2]` G=2 逐位；`[0,4,3]` G=2 空批返回空张量且为叶子。
5. 梯度：`input/gamma/beta` 均 `requires_grad=true`，输出 `requires_grad=true`、
   `graph_size()>1`，backward 后三者梯度非零。
6. affine dtype 不匹配：输入 F32 + gamma F64 抛
   `DTypeMismatch: operands have different dtypes: f32 vs f64`。

## 验证

- 定向测试 6/6；`moon test -p ops` 540/540；全仓 `moon test --target native` 1753/1753
  （1747 → 1753）。
- `moon fmt`、`moon check --deny-warn --target native` 与 `--target all` 通过。

## 同进程 A/B（`cmd/groupnormbench`）

`old_group_norm` 在同进程内保留原语组合路径；同输入先逐元素比较再计时。5 轮 × 20 次取
最快，连续 3 次运行范围，每次 `mismatches=0`：

| 形状，G | dtype | old ms | new ms | 倍数 |
| --- | --- | --- | --- | --- |
| `[1,32,16,16]`, G=8 | F32 | 2.582–3.239 | 0.0753–0.1141 | 24.0–34.9× |
| `[2,64,8,8]`, G=16 | F32 | 2.431–2.675 | 0.0769–0.0819 | 31.6–32.7× |
| `[1,16,32,32]`, G=4 | F32 | 4.640–5.299 | 0.141–0.177 | 26.2–33.4× |
| `[2,32,8,8]`, G=8 | F64 | 1.239–1.463 | 0.0414–0.0463 | 30.0–31.6× |

结论限于本机 native release、无梯度且 affine 同 dtype/device 的调用；训练路径仍走组合
建图，绝对耗时随机器变化。
