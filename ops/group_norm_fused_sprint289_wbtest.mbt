///|
/// Force the composed path by making the input require grad, then compare it
/// bit for bit with the no-grad fused fast path.
fn s289_compare(
  xd : Array[Double],
  gd : Array[Double],
  bd : Array[Double],
  xshape : Array[Int32],
  gshape : Array[Int32],
  bshape : Array[Int32],
  has_gamma : Bool,
  has_beta : Bool,
  dtype : @core.DType,
  num_groups : Int32,
  eps : Double,
) -> Unit raise {
  let slow_gamma : @tensor.Tensor? = if has_gamma {
    Some(@tensor.Tensor::from_data(gd, gshape, dtype~))
  } else {
    None
  }
  let slow_beta : @tensor.Tensor? = if has_beta {
    Some(@tensor.Tensor::from_data(bd, bshape, dtype~))
  } else {
    None
  }
  let slow = group_norm(
    @tensor.Tensor::from_data(xd, xshape, dtype~, requires_grad=true),
    slow_gamma,
    slow_beta,
    num_groups~,
    eps~,
  )
  let fast = @core.no_grad(fn() raise @core.TorchError {
    let fast_gamma : @tensor.Tensor? = if has_gamma {
      Some(@tensor.Tensor::from_data(gd, gshape, dtype~))
    } else {
      None
    }
    let fast_beta : @tensor.Tensor? = if has_beta {
      Some(@tensor.Tensor::from_data(bd, bshape, dtype~))
    } else {
      None
    }
    group_norm(
      @tensor.Tensor::from_data(xd, xshape, dtype~),
      fast_gamma,
      fast_beta,
      num_groups~,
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
test "s289 group_norm fast path matches F32 composition with and without affine" {
  let xd = Array::makei(2 * 4, i => ((i * 7 % 13).to_double() - 6.0) * 0.25)
  let gd = Array::makei(4, i => 0.5 + (i % 3).to_double() * 0.25)
  let bd = Array::makei(4, i => -0.75 + (i % 4).to_double() * 0.125)
  s289_compare(xd, gd, bd, [2, 4], [4], [4], true, true, @core.F32, 2, 1.0e-5)
  s289_compare(xd, gd, bd, [2, 4], [4], [4], true, false, @core.F32, 2, 1.0e-5)
  s289_compare(xd, gd, bd, [2, 4], [4], [4], false, true, @core.F32, 2, 1.0e-5)
  s289_compare(xd, gd, bd, [2, 4], [4], [4], false, false, @core.F32, 2, 1.0e-5)
}

///|
test "s289 group_norm fast path matches rank-3 and rank-4 channels" {
  let x3 = Array::makei(2 * 6 * 5, i => {
    ((i * 11 % 19).to_double() - 9.0) * 0.1875
  })
  let g3 = Array::makei(6, i => 0.75 + (i % 5).to_double() * 0.125)
  let b3 = Array::makei(6, i => -0.5 + (i % 3).to_double() * 0.25)
  s289_compare(
    x3,
    g3,
    b3,
    [2, 6, 5],
    [6],
    [6],
    true,
    true,
    @core.F32,
    3,
    1.0e-5,
  )
  let x4 = Array::makei(8 * 3 * 4, i => {
    ((i * 13 % 23).to_double() - 11.0) * 0.0625
  })
  let g4 = Array::makei(8, i => 0.5 + (i % 7).to_double() * 0.125)
  let b4 = Array::makei(8, i => -0.25 + (i % 4).to_double() * 0.125)
  s289_compare(
    x4,
    g4,
    b4,
    [1, 8, 3, 4],
    [8],
    [8],
    true,
    true,
    @core.F32,
    4,
    1.0e-5,
  )
  // Any shape with `numel == C` is reshaped to `[1, C, 1, 1]` by the composed path.
  s289_compare(
    x4,
    g4,
    b4,
    [1, 8, 3, 4],
    [2, 4],
    [4, 2],
    true,
    true,
    @core.F32,
    4,
    1.0e-5,
  )
}

///|
test "s289 group_norm fast path matches F64 composition bit for bit" {
  let xd = Array::makei(2 * 4 * 7, i => ((i * 5 % 17).to_double() - 8.0) * 0.375)
  let gd = Array::makei(4, i => 0.625 + (i % 3).to_double() * 0.125)
  let bd = Array::makei(4, i => -0.5 + (i % 5).to_double() * 0.0625)
  s289_compare(
    xd,
    gd,
    bd,
    [2, 4, 7],
    [4],
    [4],
    true,
    true,
    @core.F64,
    2,
    1.0e-5,
  )
}

///|
test "s289 group_norm fast path handles single-element groups and empty batches" {
  let xd = Array::makei(4, i => (i.to_double() - 1.5) * 0.25)
  s289_compare(
    xd,
    [1.0, 2.0],
    [-0.5, 0.5],
    [2, 2],
    [2],
    [2],
    true,
    true,
    @core.F32,
    2,
    1.0e-5,
  )
  let empty = @core.no_grad(fn() raise @core.TorchError {
    group_norm(
      @tensor.zeros([0, 4, 3], dtype=@core.F32),
      Some(@tensor.ones([4], dtype=@core.F32)),
      Some(@tensor.zeros([4], dtype=@core.F32)),
      num_groups=2,
    )
  })
  assert_eq(empty.shape, [0, 4, 3])
  assert_eq(empty.numel(), 0)
  assert_false(empty.requires_grad)
  assert_eq(empty.graph_size(), 1)
}

///|
test "s289 group_norm fast path leaves gradient paths traced" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 4.0, -3.0, 0.5, -1.5, 2.5, 3.5],
    [2, 4],
    dtype=@core.F64,
    requires_grad=true,
  )
  let g = @tensor.Tensor::from_data(
    [0.5, 1.5, -0.25, 0.75],
    [4],
    dtype=@core.F64,
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [-0.25, 0.75, 0.5, -1.0],
    [4],
    dtype=@core.F64,
    requires_grad=true,
  )
  let out = group_norm(x, Some(g), Some(b), num_groups=2, eps=1.0e-5)
  assert_true(out.requires_grad)
  assert_true(out.graph_size() > 1)
  out.backward_with(@tensor.ones([2, 4], dtype=@core.F64))
  match (x.grad, g.grad, b.grad) {
    (Some(dx), Some(dg), Some(db)) => {
      assert_true(dx[0] != 0.0)
      assert_true(dg[0] != 0.0)
      assert_true(db[0] != 0.0)
    }
    _ => fail("group_norm fast path dropped a gradient")
  }
}

///|
test "s289 group_norm mismatched affine dtype keeps the composed refusal" {
  let message = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        group_norm(
          @tensor.zeros([1, 4], dtype=@core.F32),
          Some(@tensor.ones([4], dtype=@core.F64)),
          None,
          num_groups=2,
        )
      }),
    )
    "no error"
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "DTypeMismatch: operands have different dtypes: f32 vs f64",
  )
}
