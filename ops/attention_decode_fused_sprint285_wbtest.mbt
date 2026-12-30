///|
/// Force the composed path by making one differentiable input require grad, then
/// compare it bit for bit with the inference-only decode fast path.
fn s285_compare(
  qd : Array[Double],
  kd : Array[Double],
  vd : Array[Double],
  qshape : Array[Int32],
  kshape : Array[Int32],
  vshape : Array[Int32],
  maskd : Array[Double]?,
  mshape : Array[Int32]?,
  mdtype : @core.DType,
  causal : Bool,
  dtype : @core.DType,
) -> Unit raise {
  let slow_q = @tensor.Tensor::from_data(qd, qshape, dtype~, requires_grad=true)
  let k = @tensor.Tensor::from_data(kd, kshape, dtype~)
  let v = @tensor.Tensor::from_data(vd, vshape, dtype~)
  let slow_mask = match (maskd, mshape) {
    (Some(md), Some(ms)) =>
      Some(@tensor.Tensor::from_data(md, ms, dtype=mdtype))
    _ => None
  }
  let fast_mask = match (maskd, mshape) {
    (Some(md), Some(ms)) =>
      Some(@tensor.Tensor::from_data(md, ms, dtype=mdtype))
    _ => None
  }
  let slow = scaled_dot_product_attention_4d(
    slow_q,
    k,
    v,
    mask?=slow_mask,
    causal~,
  )
  let fast = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention_4d(
      @tensor.Tensor::from_data(qd, qshape, dtype~),
      @tensor.Tensor::from_data(kd, kshape, dtype~),
      @tensor.Tensor::from_data(vd, vshape, dtype~),
      mask?=fast_mask,
      causal~,
    )
  })
  assert_eq(fast.shape, slow.shape)
  assert_false(fast.requires_grad)
  assert_eq(fast.graph_size(), 1)
  for i in 0..<slow.numel() {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "s285 decode fast path matches GQA composition bit for bit without a mask" {
  let b = 2
  let h = 4
  let kv = 2
  let s = 5
  let dh = 3
  let dv = 2
  let qd = Array::makei(b * h * dh, i => ((i * 7 % 13).to_double() - 6.0) * 0.25)
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 5 % 17).to_double() - 8.0) * 0.2
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 3 % 11).to_double() - 5.0) * 0.3
  })
  s285_compare(
    qd,
    kd,
    vd,
    [b, h, 1, dh],
    [b, kv, s, dh],
    [b, kv, s, dv],
    None,
    None,
    @core.F64,
    false,
    @core.F64,
  )
}

///|
test "s285 decode fast path matches GQA causal plus rank-2 additive mask" {
  let b = 1
  let h = 4
  let kv = 2
  let s = 6
  let dh = 3
  let dv = 2
  let qd = Array::makei(b * h * dh, i => {
    ((i * 11 % 19).to_double() - 9.0) * 0.125
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 7 % 23).to_double() - 11.0) * 0.2
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 3 % 13).to_double() - 6.0) * 0.4
  })
  let md = [0.0, -1.25, 0.5, 100.0, -0.75, 2.0]
  s285_compare(
    qd,
    kd,
    vd,
    [b, h, 1, dh],
    [b, kv, s, dh],
    [b, kv, s, dv],
    Some(md),
    Some([1, s]),
    @core.F64,
    true,
    @core.F64,
  )
}

///|
test "s285 decode fast path matches GQA causal plus per-head BOOL mask" {
  let b = 2
  let h = 4
  let kv = 2
  let s = 4
  let dh = 2
  let dv = 3
  let qd = Array::makei(b * h * dh, i => ((i * 3 % 11).to_double() - 5.0) * 0.2)
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 5 % 9).to_double() - 4.0) * 0.3
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 7 % 15).to_double() - 7.0) * 0.25
  })
  let md = Array::makei(b * h * s, i => {
    if i % s == 2 && i % 2 == 0 {
      0.0
    } else {
      1.0
    }
  })
  s285_compare(
    qd,
    kd,
    vd,
    [b, h, 1, dh],
    [b, kv, s, dh],
    [b, kv, s, dv],
    Some(md),
    Some([b, h, 1, s]),
    @core.BOOL,
    true,
    @core.F64,
  )
}

///|
test "s285 decode fast path mirrors F32 rounding and refuses an all-blocked BOOL mask" {
  let qd = [1.0 / 3.0, -0.7, 0.2, 1.1]
  let kd = [0.3, 0.8, -0.4, 0.2, 1.2, -0.5, -0.9, 0.7]
  let vd = [0.25, -1.5, 2.0, 0.75, -0.5, 1.25, 3.0, 2.5]
  s285_compare(
    qd,
    kd,
    vd,
    [1, 2, 1, 2],
    [1, 1, 4, 2],
    [1, 1, 4, 2],
    Some([0.0, -0.5, 1.25, 4.0]),
    Some([1, 4]),
    @core.F32,
    true,
    @core.F32,
  )
  let q = @tensor.Tensor::from_data(qd, [1, 2, 1, 2], dtype=@core.F32)
  let k = @tensor.Tensor::from_data(kd, [1, 1, 4, 2], dtype=@core.F32)
  let v = @tensor.Tensor::from_data(vd, [1, 1, 4, 2], dtype=@core.F32)
  let blocked = @tensor.Tensor::from_data(
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    [1, 2, 1, 4],
    dtype=@core.BOOL,
  )
  let msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        scaled_dot_product_attention_4d(q, k, v, mask=blocked, causal=true)
      }),
    )
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
  assert_eq(msg, "attention mask leaves query row 0 with no key")
}

///|
test "s285 decode fast path stays off when a float mask requires grad" {
  let q = @tensor.Tensor::from_data([0.5, 1.0], [1, 1, 1, 2], dtype=@core.F32)
  let k = @tensor.Tensor::from_data(
    [0.25, 0.5, 1.0, -0.5],
    [1, 1, 2, 2],
    dtype=@core.F32,
  )
  let v = @tensor.Tensor::from_data([2.0, 4.0], [1, 1, 2, 1], dtype=@core.F32)
  let mask = @tensor.Tensor::from_data(
    [0.0, 0.5],
    [1, 2],
    dtype=@core.F32,
    requires_grad=true,
  )
  let out = scaled_dot_product_attention_4d(q, k, v, mask~)
  assert_true(out.requires_grad)
  assert_true(out.graph_size() > 1)
  out.backward_with(@tensor.ones([1, 1, 1, 1], dtype=@core.F32))
  match mask.grad {
    Some(g) => {
      assert_eq(g.length(), 2)
      assert_true(g[0].abs() > 1.0e-8 || g[1].abs() > 1.0e-8)
    }
    None => fail("float mask did not receive a gradient")
  }
}
