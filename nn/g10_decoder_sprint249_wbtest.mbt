///|
/// A plain dot product, hoisted to file scope: `@ops.sum` / `@ops.mul` raise, and a
/// `let f = fn …` closure cannot be used as a value here.
fn s249_score(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> Double raise @core.TorchError {
  @ops.sum(@ops.mul(a, b)).data[0]
}

///|
/// S249 / 0.1.403：decoder 三件套（G10 的一部分）
///
/// 外部复核（`mtorch-缺口总清单-0.1.397.md` G10）记了三件事：`nn` 没有 `RMSNorm`、
/// 没有 `RoPE`、`MultiheadAttention` 只吃 `[1, T, D]` 且没有掩码。前两件是"必须
/// 在项目侧手写"，第三件是"batch=2 直接报错"。
///
/// 这三件事的判据强度差别很大，用例按各自的失败方式写：
///
///   - `RMSNorm` 与 `LayerNorm` 只差"减不减均值"。常值行是唯一能把两者分开的输入：
///     `LayerNorm` 给 0，`RMSNorm` 给 1。只测随机输入时，写错的实现（先减均值再除
///     RMS）会给出与正确答案接近的数字，断言照样绿；
///   - `RoPE` 的**成对**旋转只在相对位置上可见。做成"前后半各转一次"的错实现仍然
///     保持每个向量的范数、单独看很合理，只有 `dot(rope(q,m), rope(k,n))` 不再只依赖
///     `m - n` 时才会暴露。所以这里钉的是相对位置，不是范数；
///   - `MultiheadAttention` 的批量必须与逐样本**逐位**可比，否则"支持 batch"这类
///     改动可以靠一个 reshape 把数据错开却仍然跑出漂亮形状。

///|
test "s249 rms norm divides by the root mean square and keeps the direction" {
  let layer = RMSNorm::new(2)
  // rms([3, 4]) = sqrt(25 / 2) = 3.5355..., so the layer is the unit vector
  // along (3, 4) -- RMSNorm never changes the direction.
  let y = layer.apply(@tensor.Tensor::from_data([3.0, 4.0], [1, 2]))
  let scale = (12.5 : Double).sqrt()
  assert_true((y.data[0] - 3.0 / scale).abs() < 1.0e-6)
  assert_true((y.data[1] - 4.0 / scale).abs() < 1.0e-6)
}

///|
test "s249 rms norm maps a constant row to one, unlike layer norm's zero" {
  // The one input that separates RMSNorm from LayerNorm: no mean subtraction.
  let rms = RMSNorm::new(3)
  let y = rms.apply(@tensor.Tensor::from_data([2.0, 2.0, 2.0], [1, 3]))
  for v in y.data {
    assert_true((v - 1.0).abs() < 1.0e-6)
  }
  let layer_norm = LayerNorm::new(3)
  let z = layer_norm.apply(@tensor.Tensor::from_data([2.0, 2.0, 2.0], [1, 3]))
  for v in z.data {
    assert_true(v.abs() < 1.0e-6)
  }
}

///|
test "s249 rms norm scales by its weight and backpropagates into it" {
  let layer = RMSNorm::new(2)
  layer.weight.set_at([0], 2.0)
  let x = @tensor.Tensor::from_data([3.0, 4.0], [1, 2], requires_grad=true)
  let y = layer.apply(x)
  let scale = (12.5 : Double).sqrt()
  assert_true((y.data[0] - 2.0 * 3.0 / scale).abs() < 1.0e-6)
  @ops.sum(y).backward()
  let gx = x.grad.unwrap()
  let gw = layer.weight.grad.unwrap()
  // `sum(y)` with weight `[2, 1]` is `(2a + b) / sqrt((a^2 + b^2) / 2)`. The
  // finite difference has to differentiate *that*, which is why it is spelled out
  // instead of reusing the forward formula.
  let eps = 1.0e-4
  let f = fn(a : Double, b : Double) {
    let s = ((a * a + b * b) / 2.0).sqrt()
    (2.0 * a + b) / s
  }
  let fd_a = (f(3.0 + eps, 4.0) - f(3.0 - eps, 4.0)) / (2.0 * eps)
  let fd_b = (f(3.0, 4.0 + eps) - f(3.0, 4.0 - eps)) / (2.0 * eps)
  assert_true((gx[0] - fd_a).abs() < 1.0e-3)
  assert_true((gx[1] - fd_b).abs() < 1.0e-3)
  // The weight's gradient is the normalised input it multiplied.
  assert_true((gw[0] - 3.0 / scale).abs() < 1.0e-6)
  assert_true((gw[1] - 4.0 / scale).abs() < 1.0e-6)
}

///|
test "s249 rms norm answers an all-zero row with zero, and refuses bad arguments" {
  let layer = RMSNorm::new(2)
  let y = layer.apply(@tensor.Tensor::from_data([0.0, 0.0], [1, 2]))
  // With eps > 0 the denominator is sqrt(eps), so the answer is 0 rather than NaN.
  assert_eq(y.data, [0.0, 0.0])
  let bad_eps = try {
    ignore(RMSNorm::new(2, eps=-1.0))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(bad_eps, "RMSNorm eps must be finite and non-negative, got -1")
  let bad_dim = try {
    ignore(RMSNorm::new(0))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(bad_dim, "RMSNorm needs a positive dim, got 0")
  let bad_width = try {
    ignore(layer.apply(@tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3])))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_true(bad_width.contains("RMSNorm expects a last axis of 2"))
}

///|
test "s249 rope theta halves the frequency every two slots" {
  let theta = rope_theta(4, base=10000.0)
  assert_true((theta[0] - 1.0).abs() < 1.0e-12)
  // theta_1 = 10000^(-2/4) = 1e-2
  assert_true((theta[1] - 0.01).abs() < 1.0e-12)
  let odd = try {
    ignore(rope_theta(3))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(odd)
}

///|
test "s249 rope preserves each vector's norm" {
  let x = @tensor.Tensor::from_data(
    [0.3, -1.2, 2.0, 0.5, 0.7, 0.1, -0.9, 1.4],
    [1, 2, 4],
  )
  let y = apply_rope(x, offset=5)
  assert_eq(y.shape, [1, 2, 4])
  let mut t = 0
  while t < 2 {
    let mut a = 0.0
    let mut b = 0.0
    for d in 0..<4 {
      a = a + x.data[t * 4 + d] * x.data[t * 4 + d]
      b = b + y.data[t * 4 + d] * y.data[t * 4 + d]
    }
    assert_true((a - b).abs() < 1.0e-6)
    t = t + 1
  }
}

///|
test "s249 rope's dot product depends only on the distance between positions" {
  // The property that makes RoPE useful and that a "rotate each half separately"
  // implementation silently breaks. Positions (m, n) and (0, n - m) must give the
  // same score.
  let q = @tensor.Tensor::from_data([0.4, -0.7, 1.1, 0.25], [1, 1, 4])
  let k = @tensor.Tensor::from_data([0.9, 0.3, -0.6, 0.8], [1, 1, 4])
  // `apply_rope` raises, and a closure cannot be used as a plain value here, so
  // the four rotations are spelled out. Ugly, but it keeps the assertion on the
  // property instead of on a helper's plumbing.
  let q3 = apply_rope(q, offset=3)
  let k7 = apply_rope(k, offset=7)
  let q0 = apply_rope(q, offset=0)
  let k4 = apply_rope(k, offset=4)
  let q5 = apply_rope(q, offset=5)
  let k9 = apply_rope(k, offset=9)
  let q4 = apply_rope(q, offset=4)
  let k4b = apply_rope(k, offset=4)
  let s1 = s249_score(q3, k7)
  let s2 = s249_score(q0, k4)
  assert_true((s1 - s2).abs() < 1.0e-6)
  // And the distance is what matters, not the pair: shifting both by 2 is a no-op.
  let s3 = s249_score(q5, k9)
  assert_true((s1 - s3).abs() < 1.0e-6)
  // A score at distance 0 is the plain dot product of q against k.
  let s0 = s249_score(q4, k4b)
  assert_true((s0 - s249_score(q, k)).abs() < 1.0e-6)
}

///|
test "s249 rope table's offset agrees with the longer table's row" {
  let (cos_all, sin_all) = rope_table(4, 4, offset=0)
  let (cos_tail, sin_tail) = rope_table(1, 4, offset=3)
  for d in 0..<4 {
    assert_true((cos_all.data[3 * 4 + d] - cos_tail.data[d]).abs() < 1.0e-12)
    assert_true((sin_all.data[3 * 4 + d] - sin_tail.data[d]).abs() < 1.0e-12)
  }
}

///|
test "s249 multi-head attention runs a batch of two exactly like two singles" {
  let mha = MultiheadAttention::new(4, 2, seed=77)
  let a = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
    [1, 3, 4],
  )
  let b = @tensor.Tensor::from_data(
    [-0.1, 0.4, -0.3, 0.2, 0.6, -0.5, 0.8, -0.7, 0.2, 0.9, -0.4, 0.1],
    [1, 3, 4],
  )
  let paired = @ops.concat(a, b, dim=0)
  let batched = mha.apply(paired)
  let single_a = mha.apply(a)
  let single_b = mha.apply(b)
  assert_eq(batched.shape, [2, 3, 4])
  for i in 0..<12 {
    assert_true((batched.data[i] - single_a.data[i]).abs() < 1.0e-6)
    assert_true((batched.data[12 + i] - single_b.data[i]).abs() < 1.0e-6)
  }
}

///|
test "s249 multi-head attention's causal mode hides every future token" {
  let mha = MultiheadAttention::new(4, 1, seed=91)
  let base = [
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6,
  ]
  // Changing the last token must not move the first three outputs when causal,
  // and must move them all when not.
  let changed = base.copy()
  // Touch the last token's first slot: index 3 * 4.
  changed[12] = 5.0
  let open = mha.apply(@tensor.Tensor::from_data(base, [1, 4, 4]))
  let open2 = mha.apply(@tensor.Tensor::from_data(changed, [1, 4, 4]))
  let causal = mha.apply(
    @tensor.Tensor::from_data(base, [1, 4, 4]),
    causal=true,
  )
  let causal2 = mha.apply(
    @tensor.Tensor::from_data(changed, [1, 4, 4]),
    causal=true,
  )
  let mut open_moved = false
  let mut causal_moved_early = false
  for i in 0..<12 {
    if (open.data[i] - open2.data[i]).abs() > 1.0e-6 {
      open_moved = true
    }
    if (causal.data[i] - causal2.data[i]).abs() > 1.0e-6 {
      causal_moved_early = true
    }
  }
  assert_true(open_moved)
  assert_true(!causal_moved_early)
  // The last position still sees its own (changed) token.
  assert_true((causal.data[12] - causal2.data[12]).abs() > 1.0e-6)
}

///|
test "s249 multi-head attention keeps only what the mask allows" {
  let mha = MultiheadAttention::new(4, 1, seed=93)
  let x = @tensor.Tensor::from_data(
    [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4],
    [1, 3, 4],
  )
  // A BOOL mask that keeps only the first key for every query row. `from_data`
  // takes doubles and casts; 1 = keep, 0 = block (0.1.401 semantics).
  let mask = @tensor.Tensor::from_data(
    [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [3, 3],
    dtype=@core.BOOL,
  )
  let y = mha.apply(x, mask=Some(mask))
  // Every row now attends to v[0] alone, so all three rows are identical.
  for d in 0..<4 {
    assert_true((y.data[d] - y.data[4 + d]).abs() < 1.0e-6)
    assert_true((y.data[d] - y.data[8 + d]).abs() < 1.0e-6)
  }
}
