///|
/// 4-D 掩码在 head 轴上按 `1` 广播：`[b, 1, T, S]` 应该与「先物化 `b·H` 份掩码再逐个传」
/// 逐位同一份答案。
///
/// 下游（moonmind #16）报的是 `[1, 1, 16, 16]` 被 `ShapeMismatch` 拒：
/// `attention mask shape [1, 1, 16, 16] must be [1, 8, 16, 16]`，而 `reshape` 不能把
/// 1 份扩成 8 份，调用方只能自己物化 nh 份（8× 内存 + 8× 拷贝）。0.1.466 放开过
/// batch 轴与 head 轴的 `1`，0.1.467 放开过 `H_kv`——这两条用例就是把「放开」变成
/// 可复核的判据：不是「不报错」，而是**与显式物化的答案逐位相同**。

///|
fn attn_mask_tensor(
  shape : Array[Int32],
  seed : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let n = shape[0] * shape[1] * shape[2] * shape[3]
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = ((i * 5 % 17).to_double() - 8.0) * seed
  }
  @tensor.Tensor::from_data(data, shape)
}

///|
fn attn_qkv(
  b : Int32,
  heads : Int32,
  kv : Int32,
  t : Int32,
  s : Int32,
  dh : Int32,
  seed : Double,
) -> (@tensor.Tensor, @tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let q = @tensor.Tensor::from_data(Array::make(b * heads * t * dh, seed), [
    b, heads, t, dh,
  ])
  let k = @tensor.Tensor::from_data(Array::make(b * kv * s * dh, seed * 0.5), [
    b, kv, s, dh,
  ])
  let v = @tensor.Tensor::from_data(Array::make(b * kv * s * dh, seed * 0.75), [
    b, kv, s, dh,
  ])
  (q, k, v)
}

///|
/// 断言 `fast` 与 `slow` 逐位相同，不同就报出第一个位置。
fn assert_same(
  name : String,
  fast : @tensor.Tensor,
  slow : @tensor.Tensor,
) -> Unit raise @core.TorchError {
  // 报第一个不同的位置，而不是只说「有一个不同」：这一族用例的失败通常是某个
  // 头的映射写错了，位置就指向那个头。
  let mut diff = -1
  let mut i = 0
  while i < fast.data.length() && i < slow.data.length() {
    if fast.data[i] != slow.data[i] && diff < 0 {
      diff = i
    }
    i = i + 1
  }
  if diff >= 0 {
    raise @core.InvalidArgument(
      "\{name}: element \{diff} differs: \{fast.data[diff]} != \{slow.data[diff]}",
    )
  }
  if fast.data.length() != slow.data.length() {
    raise @core.InvalidArgument(
      "\{name}: \{fast.data.length()} vs \{slow.data.length()} elements",
    )
  }
}

///|
test "attention 4-D mask: head axis 1 broadcasts, bit-identical to the materialised mask" {
  let (q, k, v) = attn_qkv(1, 8, 4, 16, 16, 4, 0.375)
  let full = attn_mask_tensor([1, 8, 16, 16], 0.125)
  // 取 head 0 那块当「所有头共用」的那一份：`[1, 1, 16, 16]`。
  let shared = narrow(narrow(full, 0, 0, 1), 1, 0, 1)
  assert_eq(shared.shape, [1, 1, 16, 16])
  let expanded = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=full,
    causal=false,
    scale=0.25,
  )
  let broadcast = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=shared,
    causal=false,
    scale=0.25,
  )
  assert_same("head-1 broadcast", broadcast, expanded)
}

///|
test "attention 4-D mask: batch axis 1 broadcasts over b > 1" {
  let (q, k, v) = attn_qkv(2, 4, 2, 8, 8, 4, 0.5)
  let full = attn_mask_tensor([2, 4, 8, 8], 0.25)
  let shared = narrow(full, 0, 0, 1)
  assert_eq(shared.shape, [1, 4, 8, 8])
  let expanded = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=full,
    causal=false,
    scale=0.5,
  )
  let broadcast = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=shared,
    causal=false,
    scale=0.5,
  )
  assert_same("batch-1 broadcast", broadcast, expanded)
}

///|
test "attention 4-D mask: 1 x 1 broadcasts on both axes at once" {
  let (q, k, v) = attn_qkv(2, 4, 2, 8, 8, 4, 0.625)
  let full = attn_mask_tensor([2, 4, 8, 8], 0.25)
  let shared = narrow(narrow(full, 0, 0, 1), 1, 0, 1)
  assert_eq(shared.shape, [1, 1, 8, 8])
  let expanded = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=full,
    causal=false,
    scale=1.0,
  )
  let broadcast = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=shared,
    causal=false,
    scale=1.0,
  )
  assert_same("1 x 1 broadcast", broadcast, expanded)
}

///|
test "attention 4-D mask: 1 x 1 BOOL keeps the causal block on top of it" {
  // BOOL 掩码是 keep/block，因果是在它之后再叠加的一条；`[1, 1, T, S]` 全 keep 时，
  // 结果必须与「不给掩码 + causal」逐位相同。
  let (q, k, v) = attn_qkv(1, 4, 2, 8, 8, 4, 0.25)
  let keep = @tensor.Tensor::from_data(
    Array::make(64, 1.0),
    [1, 1, 8, 8],
    dtype=@core.BOOL,
  )
  let with_keep = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=keep,
    causal=true,
    scale=0.5,
  )
  let plain = scaled_dot_product_attention_4d(q, k, v, causal=true, scale=0.5)
  assert_same("bool 1x1 + causal", with_keep, plain)
}
