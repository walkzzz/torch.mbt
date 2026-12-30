///|
/// Force the composed path by making the input require grad, then compare it
/// bit for bit with the no-grad fused fast path.
fn s288_compare(
  xd : Array[Double],
  gd : Array[Double],
  bd : Array[Double],
  xshape : Array[Int32],
  gshape : Array[Int32],
  bshape : Array[Int32],
  dtype : @core.DType,
  eps : Double,
) -> Unit raise {
  let slow = layer_norm(
    @tensor.Tensor::from_data(xd, xshape, dtype~, requires_grad=true),
    @tensor.Tensor::from_data(gd, gshape, dtype~),
    @tensor.Tensor::from_data(bd, bshape, dtype~),
    eps~,
  )
  let fast = @core.no_grad(fn() raise @core.TorchError {
    layer_norm(
      @tensor.Tensor::from_data(xd, xshape, dtype~),
      @tensor.Tensor::from_data(gd, gshape, dtype~),
      @tensor.Tensor::from_data(bd, bshape, dtype~),
      eps~,
    )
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
test "s288 layer_norm fast path matches F32 composition bit for bit" {
  let d = 8
  let xd = Array::makei(2 * 3 * d, i => {
    ((i * 11 % 23).to_double() - 11.0) * 0.1875
  })
  let gd = Array::makei(d, i => 0.5 + (i % 5).to_double() * 0.25)
  let bd = Array::makei(d, i => -0.75 + (i % 3).to_double() * 0.125)
  s288_compare(xd, gd, bd, [2, 3, d], [d], [d], @core.F32, 1.0e-5)
  s288_compare(xd, gd, bd, [2, 3, d], [1, d], [d], @core.F32, 1.0e-5)
  s288_compare(xd, gd, bd, [2, 3, d], [d], [1, d], @core.F32, 1.0e-6)
}

///|
test "s288 layer_norm fast path matches F64 at a non-trivial width" {
  let d = 96
  let xd = Array::makei(5 * 7 * d, i => {
    ((i * 13 % 29).to_double() - 14.0) * 0.125
  })
  let gd = Array::makei(d, i => 0.75 + (i % 7).to_double() * 0.0625)
  let bd = Array::makei(d, i => -0.5 + (i % 9).to_double() * 0.03125)
  s288_compare(xd, gd, bd, [5, 7, d], [d], [d], @core.F64, 1.0e-5)
}

///|
test "s288 layer_norm fast path matches the decode shape at width 768" {
  let d = 768
  let xd = Array::makei(d, i => ((i * 17 % 37).to_double() - 18.0) * 0.0625)
  let gd = Array::makei(d, i => 0.5 + (i % 11).to_double() * 0.125)
  let bd = Array::makei(d, i => -0.25 + (i % 13).to_double() * 0.0625)
  s288_compare(xd, gd, bd, [1, 1, d], [1, d], [d], @core.F32, 1.0e-5)
}

///|
test "s288 layer_norm fast path matches F16 and BF16 casts bit for bit" {
  let d = 9
  let xd = Array::makei(3 * d, i => ((i * 7 % 19).to_double() - 9.0) * 0.375)
  let gd = Array::makei(d, i => 0.625 + (i % 4).to_double() * 0.25)
  let bd = Array::makei(d, i => -0.5 + (i % 5).to_double() * 0.125)
  s288_compare(xd, gd, bd, [3, d], [d], [d], @core.F16, 1.0e-5)
  s288_compare(xd, gd, bd, [3, d], [d], [d], @core.BF16, 1.0e-5)
}

///|
test "s288 layer_norm fast path handles width one and empty batches" {
  s288_compare([2.5, -1.0], [1.25], [-0.5], [2, 1], [1], [1], @core.F32, 1.0e-5)
  let empty = @core.no_grad(fn() raise @core.TorchError {
    layer_norm(
      @tensor.zeros([0, 5], dtype=@core.F32),
      @tensor.ones([5], dtype=@core.F32),
      @tensor.zeros([5], dtype=@core.F32),
    )
  })
  assert_eq(empty.shape, [0, 5])
  assert_eq(empty.numel(), 0)
  assert_false(empty.requires_grad)
  assert_eq(empty.graph_size(), 1)
}

///|
test "s288 layer_norm fast path leaves gradient paths traced" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 4.0, -3.0],
    [2, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let g = @tensor.Tensor::from_data(
    [0.5, 1.5],
    [2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [-0.25, 0.75],
    [2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let out = layer_norm(x, g, b, eps=1.0e-5)
  assert_true(out.requires_grad)
  assert_true(out.graph_size() > 1)
  out.backward_with(@tensor.ones([2, 2], dtype=@core.F64))
  match (x.grad, g.grad, b.grad) {
    (Some(dx), Some(dg), Some(db)) => {
      assert_true(dx[0] != 0.0)
      assert_true(dg[0] != 0.0)
      assert_true(db[0] != 0.0)
    }
    _ => fail("layer_norm fast path dropped a gradient")
  }
}

///|
test "s288 layer_norm unsupported affine shapes still follow the composed path" {
  // `[d, 1]` is outside the fused path's `[d]` / `[1, d]` gate; the composed
  // path still applies its normal broadcast semantics unchanged.
  let out = layer_norm(
    @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2], dtype=@core.F64),
    @tensor.Tensor::from_data([1.0, 1.0], [2, 1], dtype=@core.F64),
    @tensor.Tensor::from_data([0.0, 0.0], [2, 1], dtype=@core.F64),
  )
  assert_eq(out.shape, [2, 2])
  assert_true((out.data[0] + 1.0).abs() < 1.0e-4)
  assert_true((out.data[1] - 1.0).abs() < 1.0e-4)
  assert_true((out.data[2] + 1.0).abs() < 1.0e-4)
  assert_true((out.data[3] - 1.0).abs() < 1.0e-4)
}
