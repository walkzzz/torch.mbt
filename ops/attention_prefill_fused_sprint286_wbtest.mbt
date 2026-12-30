///|
/// Force the composed path by making Q require grad, then compare it bit for
/// bit with the inference-only prefill fast path.
fn s286_compare(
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
test "s286 prefill fast path matches GQA row kernel bit for bit without a mask" {
  let b = 2
  let h = 4
  let kv = 2
  let t = 3
  let s = 5
  let dh = 3
  let dv = 2
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 7 % 13).to_double() - 6.0) * 0.25
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 5 % 17).to_double() - 8.0) * 0.2
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 3 % 11).to_double() - 5.0) * 0.3
  })
  s286_compare(
    qd,
    kd,
    vd,
    [b, h, t, dh],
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
test "s286 prefill fast path matches F32 causal plus rank-2 additive mask" {
  let b = 1
  let h = 4
  let kv = 2
  let t = 4
  let s = 6
  let dh = 5
  let dv = 3
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 11 % 19).to_double() - 9.0) * 0.125
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 7 % 23).to_double() - 11.0) * 0.2
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 3 % 13).to_double() - 6.0) * 0.4
  })
  let md = Array::makei(t * s, i => ((i * 5 % 11).to_double() - 5.0) * 0.75)
  s286_compare(
    qd,
    kd,
    vd,
    [b, h, t, dh],
    [b, kv, s, dh],
    [b, kv, s, dv],
    Some(md),
    Some([t, s]),
    @core.F32,
    true,
    @core.F32,
  )
}

///|
test "s286 prefill fast path matches GQA causal plus per-head BOOL mask" {
  let b = 2
  let h = 4
  let kv = 2
  let t = 5
  let s = 5
  let dh = 3
  let dv = 2
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 3 % 11).to_double() - 5.0) * 0.2
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 5 % 9).to_double() - 4.0) * 0.3
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 7 % 15).to_double() - 7.0) * 0.25
  })
  let md = Array::makei(b * h * t * s, i => {
    if i % s == 3 && i % 2 == 1 {
      0.0
    } else {
      1.0
    }
  })
  s286_compare(
    qd,
    kd,
    vd,
    [b, h, t, dh],
    [b, kv, s, dh],
    [b, kv, s, dv],
    Some(md),
    Some([b, h, t, s]),
    @core.BOOL,
    true,
    @core.F64,
  )
}

///|
test "s286 prefill fast path matches tiled kernel and shared BOOL mask above 64 rows" {
  let b = 1
  let h = 2
  let kv = 1
  let t = 66
  let s = 70
  let dh = 5
  let dv = 3
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 13 % 29).to_double() - 14.0) * 0.125
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 7 % 31).to_double() - 15.0) * 0.1
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 5 % 17).to_double() - 8.0) * 0.2
  })
  let md = Array::makei(t * s, i => {
    if i % s == 2 || i % s == 9 {
      0.0
    } else {
      1.0
    }
  })
  s286_compare(
    qd,
    kd,
    vd,
    [b, h, t, dh],
    [b, kv, s, dh],
    [b, kv, s, dv],
    Some(md),
    Some([t, s]),
    @core.F32,
    true,
    @core.F32,
  )
}

///|
test "s286 prefill fast path matches tiled kernel with per-head float mask" {
  let b = 1
  let h = 3
  let kv = 1
  let t = 65
  let s = 67
  let dh = 4
  let dv = 3
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 5 % 19).to_double() - 9.0) * 0.15
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 3 % 23).to_double() - 11.0) * 0.2
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 7 % 13).to_double() - 6.0) * 0.25
  })
  let md = Array::makei(b * h * t * s, i => {
    ((i * 11 % 17).to_double() - 8.0) * 0.5
  })
  s286_compare(
    qd,
    kd,
    vd,
    [b, h, t, dh],
    [b, kv, s, dh],
    [b, kv, s, dv],
    Some(md),
    Some([b, h, t, s]),
    @core.F64,
    true,
    @core.F64,
  )
}

///|
test "s286 prefill fast path refuses a shared all-blocked BOOL row with the same message" {
  let q = @tensor.Tensor::from_data(
    [0.5, 1.0, -0.25, 0.75, 0.2, -0.4, 0.1, 0.3, 0.6, -0.2, 0.9, 0.4],
    [1, 2, 3, 2],
    dtype=@core.F64,
  )
  let k = @tensor.Tensor::from_data(
    [0.25, 0.5, 1.0, -0.5, 0.3, 0.2, -0.1, 0.4],
    [1, 1, 4, 2],
    dtype=@core.F64,
  )
  let v = @tensor.Tensor::from_data(
    [2.0, 4.0, -1.0, 0.5, 0.75, 1.5, 3.0, -2.0],
    [1, 1, 4, 2],
    dtype=@core.F64,
  )
  let blocked = @tensor.Tensor::from_data(
    [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
    [3, 4],
    dtype=@core.BOOL,
  )
  let msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        scaled_dot_product_attention_4d(q, k, v, mask=blocked)
      }),
    )
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
  assert_eq(msg, "attention mask leaves query row 1 with no key")
}

///|
test "s286 prefill fast path refuses a per-head all-blocked BOOL row with the same message" {
  let q = @tensor.Tensor::from_data(
    [0.5, 1.0, -0.25, 0.75, 0.2, -0.4, 0.1, 0.3, 0.6, -0.2, 0.9, 0.4],
    [1, 2, 3, 2],
    dtype=@core.F32,
  )
  let k = @tensor.Tensor::from_data(
    [0.25, 0.5, 1.0, -0.5, 0.3, 0.2, -0.1, 0.4],
    [1, 1, 4, 2],
    dtype=@core.F32,
  )
  let v = @tensor.Tensor::from_data(
    [2.0, 4.0, -1.0, 0.5, 0.75, 1.5, 3.0, -2.0],
    [1, 1, 4, 2],
    dtype=@core.F32,
  )
  let blocked = @tensor.Tensor::from_data(
    [
      1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
      1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    ],
    [1, 2, 3, 4],
    dtype=@core.BOOL,
  )
  let msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        scaled_dot_product_attention_4d(q, k, v, mask=blocked)
      }),
    )
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
  assert_eq(msg, "attention mask leaves query row 1 with no key")
}

///|
test "s286 prefill fast path stays off when a float mask requires grad" {
  let q = @tensor.Tensor::from_data(
    [0.5, 1.0, 0.25, -0.75],
    [1, 1, 2, 2],
    dtype=@core.F32,
  )
  let k = @tensor.Tensor::from_data(
    [0.25, 0.5, 1.0, -0.5],
    [1, 1, 2, 2],
    dtype=@core.F32,
  )
  let v = @tensor.Tensor::from_data(
    [2.0, 4.0, -1.0, 0.5],
    [1, 1, 2, 2],
    dtype=@core.F32,
  )
  let mask = @tensor.Tensor::from_data(
    [0.0, 0.5, -0.25, 0.75],
    [2, 2],
    dtype=@core.F32,
    requires_grad=true,
  )
  let out = scaled_dot_product_attention_4d(q, k, v, mask~)
  assert_true(out.requires_grad)
  assert_true(out.graph_size() > 1)
  out.backward_with(@tensor.ones([1, 1, 2, 2], dtype=@core.F32))
  match mask.grad {
    Some(g) => {
      assert_eq(g.length(), 4)
      let mut non_zero = 0
      for i in 0..<g.length() {
        if g[i].abs() > 1.0e-8 {
          non_zero = non_zero + 1
        }
      }
      assert_true(non_zero > 0)
    }
    None => fail("float mask did not receive a gradient")
  }
}
