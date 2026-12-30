///|
/// S291: `RMSNorm` no-grad fused fast path.
///
/// The composed path is `mul(x, x) -> mean_dim -> add_scalar -> sqrt -> div ->
/// mul(weight)`. The fast path must reproduce every dtype rounding point bit
/// for bit, stay a gradient leaf when no graph is needed, and leave the
/// composed path (and its error wording / broadcast semantics) untouched
/// whenever it declines.

///|
fn s291_make_rn(
  dim : Int32,
  eps : Double,
  wd : Array[Double],
  wshape : Array[Int32],
  dtype : @core.DType,
) -> RMSNorm raise @core.TorchError {
  {
    dim,
    eps,
    weight: @tensor.Tensor::from_data(wd, wshape, dtype~, requires_grad=true),
  }
}

///|
fn s291_compare(
  wd : Array[Double],
  wshape : Array[Int32],
  xd : Array[Double],
  shape : Array[Int32],
  dtype : @core.DType,
  eps : Double,
) -> Unit raise {
  let dim = shape[shape.length() - 1]
  let rn = s291_make_rn(dim, eps, wd, wshape, dtype)
  let slow = rn.apply(
    @tensor.Tensor::from_data(xd, shape, dtype~, requires_grad=true),
  )
  let fast = @core.no_grad(fn() raise @core.TorchError {
    rn.apply(@tensor.Tensor::from_data(xd, shape, dtype~))
  })
  assert_eq(fast.shape, slow.shape)
  assert_false(fast.requires_grad)
  assert_eq(fast.graph_size(), 1)
  assert_eq(fast.numel(), slow.numel())
  for i in 0..<slow.numel() {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "s291 rms_norm fast path matches F32 composition bit for bit" {
  let wd = Array::makei(8, i => 0.5 + (i % 5).to_double() * 0.25)
  let xd = Array::makei(2 * 3 * 8, i => {
    ((i * 13 % 29).to_double() - 14.0) * 0.1875
  })
  s291_compare(wd, [8], xd, [2, 3, 8], @core.F32, 1.0e-6)
  s291_compare(wd, [8], xd, [2, 3, 8], @core.F32, 0.0)
  let w7 = Array::makei(7, i => -0.75 + (i % 3).to_double() * 0.5)
  let x7 = Array::makei(4 * 7, i => ((i * 11 % 23).to_double() - 11.0) * 0.3125)
  s291_compare(w7, [7], x7, [4, 7], @core.F32, 1.0e-5)
}

///|
test "s291 rms_norm fast path matches F64 and F16/BF16 compositions" {
  let wd = Array::makei(96, i => 0.75 + (i % 11).to_double() * 0.125)
  let xd = Array::makei(5 * 7 * 96, i => {
    ((i * 17 % 37).to_double() - 18.0) * 0.0625
  })
  s291_compare(wd, [96], xd, [5, 7, 96], @core.F64, 1.0e-6)
  let w9 = [0.5, 1.25, -0.5, 0.75, 2.0, -1.0, 0.25, 1.5, 0.875]
  let x9 = Array::makei(3 * 9, i => ((i * 7 % 13).to_double() - 6.0) * 0.25)
  s291_compare(w9, [9], x9, [3, 9], @core.F16, 1.0e-6)
  s291_compare(w9, [9], x9, [3, 9], @core.BF16, 1.0e-6)
}

///|
test "s291 rms_norm fast path covers rank-1, decoder and d=1 shapes" {
  let w1 = Array::makei(16, i => 0.5 + (i % 7).to_double() * 0.125)
  let x1 = Array::makei(16, i => (i.to_double() - 7.5) * 0.25)
  s291_compare(w1, [16], x1, [16], @core.F32, 1.0e-6)
  let w768 = Array::makei(768, i => 0.5 + (i % 13).to_double() * 0.0625)
  let x768 = Array::makei(768, i => ((i * 19 % 41).to_double() - 20.0) * 0.125)
  s291_compare(w768, [768], x768, [1, 1, 768], @core.F32, 1.0e-6)
  s291_compare([1.5], [1], [3.0, -2.0, 0.5, 4.0], [4, 1], @core.F32, 1.0e-5)
  s291_compare(
    [1.5, 0.5],
    [2],
    [3.0, -2.0, 0.5, 4.0],
    [2, 2],
    @core.F32,
    1.0e-5,
  )
}

///|
test "s291 rms_norm fast path keeps all-zero row NaN semantics at eps=0" {
  let rn = s291_make_rn(4, 0.0, [1.0, 2.0, 0.5, 1.5], [4], @core.F32)
  let xd = [0.0, 0.0, 0.0, 0.0, 1.0, -2.0, 3.0, -4.0]
  let slow = rn.apply(@tensor.Tensor::from_data(xd, [2, 4], requires_grad=true))
  let fast = @core.no_grad(fn() raise @core.TorchError {
    rn.apply(@tensor.Tensor::from_data(xd, [2, 4]))
  })
  for i in 0..<slow.numel() {
    assert_true(fast.data[i].is_nan() == slow.data[i].is_nan())
    if !slow.data[i].is_nan() {
      assert_eq(fast.data[i], slow.data[i])
    }
  }
  for i in 0..<4 {
    assert_true(fast.data[i].is_nan())
  }
  assert_false(fast.data[4].is_nan())
}

///|
test "s291 rms_norm keeps graph and gradients on grad path" {
  let rn = RMSNorm::new(4)
  rn.weight.data[0] = 1.25
  rn.weight.data[1] = 0.75
  rn.weight.data[2] = -0.5
  rn.weight.data[3] = 1.5
  let x = @tensor.Tensor::from_data(
    [1.0, -2.0, 3.0, -4.0, 0.5, 1.5, -2.5, 0.25],
    [2, 4],
    requires_grad=true,
  )
  let y = rn.apply(x)
  assert_true(y.requires_grad)
  assert_true(y.graph_size() > 1)
  @ops.sum(y).backward()
  match (x.grad, rn.weight.grad) {
    (Some(gx), Some(gw)) => {
      let mut x_norm = 0.0
      let mut w_norm = 0.0
      for i in 0..<gx.length() {
        x_norm = x_norm + gx[i].abs()
      }
      for i in 0..<gw.length() {
        w_norm = w_norm + gw[i].abs()
      }
      assert_true(x_norm > 0.0)
      assert_true(w_norm > 0.0)
    }
    _ => fail("gradient missing on RMSNorm path")
  }
}

///|
test "s291 rms_norm declines on non-default weight shape and mismatches" {
  // `[1, d]` weight: numel matches but the shape is not what `new` builds, so
  // the fast path declines and the composed broadcast still yields [rows, d].
  let wd = [1.25, 0.75, -0.5, 2.0]
  let xd = Array::makei(3 * 4, i => (i.to_double() - 5.5) * 0.25)
  s291_compare(wd, [1, 4], xd, [3, 4], @core.F32, 1.0e-5)
  // dtype mismatch: input F64 against F32 weight -> DTypeMismatch from compose.
  let rn32 = RMSNorm::new(4)
  let dtype_msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        rn32.apply(@tensor.Tensor::from_data(xd, [3, 4], dtype=@core.F64))
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(dtype_msg.contains("DTypeMismatch"))
  // weight width mismatch: shape is not [d] -> compose raises ShapeMismatch.
  let rn_numel = s291_make_rn(4, 1.0e-5, [1.0, 2.0, 3.0], [3], @core.F32)
  let numel_msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        rn_numel.apply(@tensor.Tensor::from_data(xd, [3, 4]))
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(numel_msg.contains("ShapeMismatch"))
}
