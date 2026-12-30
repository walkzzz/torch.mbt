# S287 — 3-D `scaled_dot_product_attention` no-grad 融合快路（0.1.442）

## 问题与方向

0.1.440/0.1.441 的融合快路只覆盖 4-D 入口。3-D `scaled_dot_product_attention` 仍逐
batch `narrow`/`reshape` 拷贝 Q/K/V、转置 K、分配 score/probs 中间张量、`mul_scalar` /
`softmax` / `matmul`，最后 `concat` 拼回 `[B,T,D]`。3-D 每次调用只有一个头、无 mask、
无 causal，可直接复用 4-D prefill 融合核心并写最终输出。

## 实现

- `ops/attention_prefill_fused.mbt` 把融合主体抽成共享 `sdpa_fused_core`：

  ```moonbit
  fn sdpa_fused_core(
    out_shape : Array[Int32],
    b : Int32, heads : Int32, kv_heads : Int32,
    t : Int32, dh : Int32, s : Int32, dv : Int32,
    dtype : @core.DType, device : @core.Device,
    qd : Array[Double], kd : Array[Double], vd : Array[Double],
    mask : @tensor.Tensor?, causal : Bool, sc : Double,
  ) -> @tensor.Tensor raise @core.TorchError
  ```

  4-D `sdpa_4d_prefill_fused` 以 `out_shape=[B,H,T,Dv]` 调用它，行为不变；新增
  `sdpa_3d_fused` 以 `heads=1, kv_heads=1, mask=None, causal=false, dv=dh,
  out_shape=[B,T,D]` 调用，共享同一套 GQA 映射（退化为按 batch）、8 项块行内核、
  `T > 64` tiled 内核、softmax 与 cast 顺序。

- `ops/attention.mbt` 的 3-D 入口在 `B == 0` 早退之后新增分流：

  ```moonbit
  let needs_grad = @core.is_grad_enabled() &&
    (query.requires_grad || key.requires_grad || value.requires_grad)
  if t > 0 && s > 0 && !needs_grad && query.dtype.is_float() {
    check_compatible(query, key)
    check_compatible(query, value)
    return sdpa_3d_fused(query, key, value)
  }
  ```

  形状校验顺序不变（rank、batch、feature widths、value rows）；分支内兼容性检查按
  组合路径两次 `matmul` 的顺序检查 query/key 再 query/value，保留 `DTypeMismatch` /
  device 拒绝文案。非浮点 dtype 不进入快路，继续由组合路径的 `softmax` 抛
  `InvalidArgument: softmax expects a float dtype, got ...`；`T == 0`、`S == 0` 与需要
  梯度的调用保持组合路径，`B == 0` 空批次返回不变。

## 新增用例（`ops/attention_3d_fused_sprint287_wbtest.mbt`，7 条）

helper `s287_compare` 将 `slow_q.requires_grad=true` 强制组合路径，对比
`@core.no_grad` 快路；断言 shape、快路 `requires_grad == false`、`graph_size() == 1`，
并逐元素 `fast.data[i] == slow.data[i]`。

1. 批处理行内核 F64（`B=2,T=3,S=5,D=4`）：逐位一致。
2. F32 取整（`B=3,T=2,S=6,D=7`）：逐位一致。
3. tiled 路径 F64（`B=2,T=66,S=68,D=3`）：逐位一致。
4. 单点 `B=2,T=1,S=1,D=1`：逐位一致，且输出值 `3.25/-7.5`、叶子 `graph_size == 1`。
5. 空形状回退：`S=0` 得全零 `[2,3,4]`；`T=0` 得空 `[2,0,4]`。
6. 拒绝文案：全 `I32` 抛 `InvalidArgument: softmax expects a float dtype, got i32`；
   query/key 及 query/value dtype 不匹配均抛 `DTypeMismatch: operands have different
   dtypes: f32 vs f64`。
7. 需要梯度：输出 `requires_grad == true`、`graph_size > 1`，backward 后 query 收到
   非零梯度，证明未误入快路。

## 验证

- `moon test --target native ops/attention_3d_fused_sprint287_wbtest.mbt`：7/7 通过。
- `moon fmt`、`moon check --deny-warn --target all`：通过。
- `moon test --target native`：全仓 1740/1740 通过（1733 → 1740）；ops 457 → 464。

## 同进程 A/B（`cmd/attnbench`）

`old_attention_3d` 在同进程内保留旧逐 batch 组合路径（`narrow`/`reshape` 拷贝 Q/K/V、
转置 K、`softmax`、`matmul`、`concat`），同输入先逐元素比较再计时。5 轮 × 20 次取最快，
连续 3 次运行范围，每次 `mismatches=0`：

| 形状（B,T,S,D） | dtype | old ms | new ms | 倍数 |
| --- | --- | --- | --- | --- |
| 4,32,32,64 | F32 | 0.733–0.856 | 0.318–0.354 | 2.31–2.42× |
| 4,64,64,64 | F32 | 1.932–2.464 | 1.305–1.527 | 1.41–1.61× |
| 2,128,128,64 | F32 | 3.178–4.495 | 1.974–2.788 | 1.61–1.75× |
| 2,1,64,64 | F64 | 0.265–0.289 | 0.00977–0.01080 | 24.5–27.6× |

结论限于该机 native release 3-D 无 mask/causal 场景；训练路径未改，绝对耗时随机器变化。
