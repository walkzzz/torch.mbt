///|
/// S312 / 0.1.466：`scaled_dot_product_attention_4d` 的 4-D 掩码在 batch 轴或
/// head 轴为 1 时广播（`[1, 1, T, S]`、`[B, 1, T, S]`、`[1, H, T, S]`），不再要求
/// 调用方先物化 `B * H` 份同一块掩码。这里用物化后的 `[B, H, T, S]` 掩码当参照，
/// 在组合路（带梯度）、prefill 融合路（`T > 1`）与 decode 融合路（`T = 1`）上
/// 逐位对拍，并钉住拒绝文案与梯度回传到广播掩码的累加。

///|
/// 把 `[sb, sh, T, S]` 的掩码按 batch / head 轴展开成 `[B, H, T, S]`。
fn s312_expand(
  src : Array[Double],
  ms : Array[Int32],
  b : Int32,
  h : Int32,
) -> Array[Double] {
  let sb = ms[0]
  let sh = ms[1]
  let t = ms[2]
  let s = ms[3]
  let out = Array::make(b * h * t * s, 0.0)
  let mut bi = 0
  while bi < b {
    let mut hi = 0
    while hi < h {
      let src_b = if sb == 1 { 0 } else { bi }
      let src_h = if sh == 1 { 0 } else { hi }
      let src_base = (src_b * sh + src_h) * t * s
      let out_base = (bi * h + hi) * t * s
      let mut i = 0
      while i < t * s {
        out[out_base + i] = src[src_base + i]
        i = i + 1
      }
      hi = hi + 1
    }
    bi = bi + 1
  }
  out
}

///|
fn s312_same(a : @tensor.Tensor, b : @tensor.Tensor) -> Unit raise {
  assert_eq(a.shape, b.shape)
  assert_eq(a.numel(), b.numel())
  for i in 0..<a.numel() {
    assert_eq(a.data[i], b.data[i])
  }
}

///|
/// 对一组输入与一个广播 4-D 掩码（或全长 `[B, H, T, S]` 对照）跑三条路：
/// 组合路带梯度开（强制不走融合路），无梯度路按形状进 prefill（`T > 1`）或
/// decode（`T = 1`）融合核；广播掩码与展开后的全长掩码逐位相同，且无梯度路
/// 与组合路逐位相同。
fn s312_run(
  qd : Array[Double],
  kd : Array[Double],
  vd : Array[Double],
  b : Int32,
  h : Int32,
  kv : Int32,
  t : Int32,
  s : Int32,
  dh : Int32,
  dv : Int32,
  md : Array[Double],
  ms : Array[Int32],
  mdtype : @core.DType,
  causal : Bool,
  dtype : @core.DType,
) -> Unit raise {
  let qshape : Array[Int32] = [b, h, t, dh]
  let kshape : Array[Int32] = [b, kv, s, dh]
  let vshape : Array[Int32] = [b, kv, s, dv]
  let full = s312_expand(md, ms, b, h)
  let full_shape : Array[Int32] = [b, h, t, s]
  // 组合路（q 需梯度 → 不走融合核）
  let slow_b = scaled_dot_product_attention_4d(
    @tensor.Tensor::from_data(qd, qshape, dtype~, requires_grad=true),
    @tensor.Tensor::from_data(kd, kshape, dtype~),
    @tensor.Tensor::from_data(vd, vshape, dtype~),
    mask=@tensor.Tensor::from_data(md, ms, dtype=mdtype),
    causal~,
  )
  let slow_f = scaled_dot_product_attention_4d(
    @tensor.Tensor::from_data(qd, qshape, dtype~, requires_grad=true),
    @tensor.Tensor::from_data(kd, kshape, dtype~),
    @tensor.Tensor::from_data(vd, vshape, dtype~),
    mask=@tensor.Tensor::from_data(full, full_shape, dtype=mdtype),
    causal~,
  )
  s312_same(slow_b, slow_f)
  // 无梯度路：T > 1 走 prefill 融合核，T = 1 走 decode 融合核
  let fast_b = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention_4d(
      @tensor.Tensor::from_data(qd, qshape, dtype~),
      @tensor.Tensor::from_data(kd, kshape, dtype~),
      @tensor.Tensor::from_data(vd, vshape, dtype~),
      mask=@tensor.Tensor::from_data(md, ms, dtype=mdtype),
      causal~,
    )
  })
  let fast_f = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention_4d(
      @tensor.Tensor::from_data(qd, qshape, dtype~),
      @tensor.Tensor::from_data(kd, kshape, dtype~),
      @tensor.Tensor::from_data(vd, vshape, dtype~),
      mask=@tensor.Tensor::from_data(full, full_shape, dtype=mdtype),
      causal~,
    )
  })
  s312_same(fast_b, fast_f)
  s312_same(fast_b, slow_b)
  assert_eq(fast_b.graph_size(), 1)
  assert_false(fast_b.requires_grad)
}

///|
fn s312_make_bool(ms : Array[Int32], s : Int32) -> Array[Double] {
  let n = ms[0] * ms[1] * ms[2] * ms[3]
  Array::makei(n, i => {
    // 每行第 0 列一定保留（causal 下每行仍至少有一个可见 key），其余位置按
    // 元素下标变化，使不同 batch / head 的块彼此不同，广播轴取错就会对不上。
    if i % s == 0 {
      1.0
    } else if (i * 7 + 3) % 5 == 0 {
      0.0
    } else {
      1.0
    }
  })
}

///|
fn s312_make_bias(ms : Array[Int32]) -> Array[Double] {
  let n = ms[0] * ms[1] * ms[2] * ms[3]
  Array::makei(n, i => ((i * 11 % 17).to_double() - 8.0) * 0.125)
}

///|
test "s312 broadcast 4D BOOL and bias masks equal the materialised mask on prefill and grad paths" {
  let b = 2
  let h = 4
  let kv = 2
  let t = 3
  let s = 5
  let dh = 4
  let dv = 3
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 7 % 13).to_double() - 6.0) * 0.25
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 5 % 17).to_double() - 8.0) * 0.2
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 3 % 11).to_double() - 5.0) * 0.3
  })
  let shapes : Array[Array[Int32]] = [
    [1, 1, t, s],
    [b, 1, t, s],
    [1, h, t, s],
    [b, h, t, s],
  ]
  for ms in shapes {
    for causal in [false, true] {
      let bool_mask = s312_make_bool(ms, s)
      s312_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        bool_mask,
        ms,
        @core.BOOL,
        causal,
        @core.F64,
      )
      s312_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        s312_make_bias(ms),
        ms,
        @core.F64,
        causal,
        @core.F64,
      )
      s312_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        s312_make_bias(ms),
        ms,
        @core.F32,
        causal,
        @core.F32,
      )
    }
  }
}

///|
test "s312 broadcast 4D masks equal the materialised mask on the decode fused path" {
  let b = 2
  let h = 4
  let kv = 2
  let t = 1
  let s = 6
  let dh = 4
  let dv = 3
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 3 % 11).to_double() - 5.0) * 0.3
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 13 % 19).to_double() - 9.0) * 0.2
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 5 % 7).to_double() - 3.0) * 0.4
  })
  let shapes : Array[Array[Int32]] = [
    [1, 1, t, s],
    [b, 1, t, s],
    [1, h, t, s],
    [b, h, t, s],
  ]
  for ms in shapes {
    for causal in [false, true] {
      s312_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        s312_make_bool(ms, s),
        ms,
        @core.BOOL,
        causal,
        @core.F64,
      )
      s312_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        s312_make_bias(ms),
        ms,
        @core.F64,
        causal,
        @core.F64,
      )
    }
  }
}

///|
test "s312 a broadcast additive mask accumulates its gradient over every broadcast head" {
  let b = 2
  let h = 3
  let kv = 1
  let t = 3
  let s = 4
  let dh = 2
  let dv = 2
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 7 % 11).to_double() - 5.0) * 0.25
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 5 % 9).to_double() - 4.0) * 0.3
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 3 % 7).to_double() - 3.0) * 0.4
  })
  let bias = s312_make_bias([1, 1, t, s])
  let full = s312_expand(bias, [1, 1, t, s], b, h)
  let q = @tensor.Tensor::from_data(qd, [b, h, t, dh], dtype=@core.F64)
  let k = @tensor.Tensor::from_data(kd, [b, kv, s, dh], dtype=@core.F64)
  let v = @tensor.Tensor::from_data(vd, [b, kv, s, dv], dtype=@core.F64)
  let mask = @tensor.Tensor::from_data(
    bias,
    [1, 1, t, s],
    dtype=@core.F64,
    requires_grad=true,
  )
  let out = scaled_dot_product_attention_4d(q, k, v, mask~, causal=true)
  sum(out).backward()
  let g = match mask.grad {
    Some(g) => g
    None => abort("broadcast mask did not receive a gradient")
  }
  assert_eq(g.length(), t * s)
  let ref_mask = @tensor.Tensor::from_data(
    full,
    [b, h, t, s],
    dtype=@core.F64,
    requires_grad=true,
  )
  let out_ref = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=ref_mask,
    causal=true,
  )
  sum(out_ref).backward()
  let g_ref = match ref_mask.grad {
    Some(g) => g
    None => abort("materialised mask did not receive a gradient")
  }
  let n = t * s
  for i in 0..<n {
    let mut expected = 0.0
    let mut bi = 0
    while bi < b {
      let mut hi = 0
      while hi < h {
        expected = expected + g_ref[(bi * h + hi) * t * s + i]
        hi = hi + 1
      }
      bi = bi + 1
    }
    assert_true(
      (g[i] - expected).abs() < 1.0e-11,
      msg="mask gradient element \{i}: \{g[i]} != \{expected}",
    )
  }
}

///|
fn s312_shape_message(
  q : @tensor.Tensor,
  k : @tensor.Tensor,
  v : @tensor.Tensor,
  mask : @tensor.Tensor,
  no_grad : Bool,
) -> String {
  try {
    let run = fn() raise @core.TorchError {
      ignore(scaled_dot_product_attention_4d(q, k, v, mask~))
    }
    if no_grad {
      @core.no_grad(run)
    } else {
      run()
    }
    "no error"
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
test "s312 a 4D mask with a non-broadcastable batch or head axis is refused by name" {
  let q = @tensor.zeros([2, 4, 3, 2], dtype=@core.F64)
  let k = @tensor.zeros([2, 2, 4, 2], dtype=@core.F64)
  let v = @tensor.zeros([2, 2, 4, 2], dtype=@core.F64)
  // 0.1.467 起 head 轴还可以是 `H_kv`（GQA 组共享），本组 `H = 4`、`H_kv = 2`：
  // 旧用例里的 `[1, 2, 3, 4]` 现在是合法的 KV 组掩码，换 `[1, 3, 3, 4]`（3 不在
  // `{1, 2, 4}` 里）；四条文案的 head 槽随之写成 `4 or 2 or 1`。
  let cases : Array[(Array[Int32], String)] = [
    (
      [1, 3, 3, 4],
      "attention mask shape [1, 3, 3, 4] must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]",
    ),
    (
      [3, 1, 3, 4],
      "attention mask shape [3, 1, 3, 4] must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]",
    ),
    (
      [1, 1, 2, 4],
      "attention mask shape [1, 1, 2, 4] must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]",
    ),
    (
      [1, 1, 3, 5],
      "attention mask shape [1, 1, 3, 5] must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]",
    ),
  ]
  for c in cases {
    let shape = c.0
    let mask = @tensor.zeros(shape, dtype=@core.BOOL)
    assert_eq(s312_shape_message(q, k, v, mask, false), c.1)
    assert_eq(s312_shape_message(q, k, v, mask, true), c.1)
  }
  // 秩 3 的拒绝文案不变
  let rank3 = @tensor.zeros([1, 3, 4], dtype=@core.BOOL)
  let msg = try {
    ignore(scaled_dot_product_attention_4d(q, k, v, mask=rank3))
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
  assert_eq(msg, "attention mask must be [T, S] or [B, H, T, S], got rank 3")
}

///|
fn s312_row_message(
  q : @tensor.Tensor,
  k : @tensor.Tensor,
  v : @tensor.Tensor,
  mask : @tensor.Tensor,
  no_grad : Bool,
) -> String {
  try {
    let run = fn() raise @core.TorchError {
      ignore(scaled_dot_product_attention_4d(q, k, v, mask~))
    }
    if no_grad {
      @core.no_grad(run)
    } else {
      run()
    }
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
}

///|
test "s312 a broadcast BOOL mask that blocks a whole row is refused on every path" {
  let qd = Array::makei(2 * 2 * 3 * 2, i => ((i % 5).to_double() - 2.0) * 0.25)
  let kd = Array::makei(2 * 1 * 4 * 2, i => ((i % 7).to_double() - 3.0) * 0.2)
  let vd = Array::makei(2 * 1 * 4 * 2, i => ((i % 3).to_double() - 1.0) * 0.5)
  let q = @tensor.Tensor::from_data(qd, [2, 2, 3, 2], dtype=@core.F64)
  let k = @tensor.Tensor::from_data(kd, [2, 1, 4, 2], dtype=@core.F64)
  let v = @tensor.Tensor::from_data(vd, [2, 1, 4, 2], dtype=@core.F64)
  // 行 1（第二行）全零：第 0 行保留、第 1 行被整行挡掉
  let blocked : Array[Double] = []
  for r in 0..<3 {
    for _c in 0..<4 {
      blocked.push(if r == 1 { 0.0 } else { 1.0 })
    }
  }
  let mask = @tensor.Tensor::from_data(blocked, [1, 1, 3, 4], dtype=@core.BOOL)
  assert_eq(
    s312_row_message(q, k, v, mask, false),
    "attention mask leaves query row 1 with no key",
  )
  assert_eq(
    s312_row_message(q, k, v, mask, true),
    "attention mask leaves query row 1 with no key",
  )
  // decode 形状（T = 1）：全零掩码行 0 被挡
  let q1d = Array::makei(2 * 2 * 1 * 2, i => ((i % 5).to_double() - 2.0) * 0.25)
  let q1 = @tensor.Tensor::from_data(q1d, [2, 2, 1, 2], dtype=@core.F64)
  let zeros = @tensor.zeros([1, 1, 1, 4], dtype=@core.BOOL)
  assert_eq(
    s312_row_message(q1, k, v, zeros, false),
    "attention mask leaves query row 0 with no key",
  )
  assert_eq(
    s312_row_message(q1, k, v, zeros, true),
    "attention mask leaves query row 0 with no key",
  )
}
