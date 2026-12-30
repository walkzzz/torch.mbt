///|
/// S290: `BatchNorm2d` eval-mode no-grad fused fast path.
///
/// The composed eval branch is `sub -> add_scalar -> sqrt -> div -> mul -> add`
/// over `[1, C, 1, 1]` views. The fast path must reproduce every dtype rounding
/// point bit for bit, stay a gradient leaf when no graph is needed, and leave
/// the composed path (and its error wording) untouched whenever it declines.

///|
fn s290_make_bn(
  c : Int32,
  gd : Array[Double],
  bd : Array[Double],
  rmd : Array[Double],
  rvd : Array[Double],
  eps : Double,
  dtype : @core.DType,
) -> BatchNorm2d raise @core.TorchError {
  {
    gamma: @tensor.Tensor::from_data(gd, [c], dtype~, requires_grad=true),
    beta: @tensor.Tensor::from_data(bd, [c], dtype~, requires_grad=true),
    running_mean: @tensor.Tensor::from_data(rmd, [c], dtype~),
    running_var: @tensor.Tensor::from_data(rvd, [c], dtype~),
    eps,
    momentum: 0.1,
    training: false,
  }
}

///|
fn s290_compare(
  gd : Array[Double],
  bd : Array[Double],
  rmd : Array[Double],
  rvd : Array[Double],
  xd : Array[Double],
  shape : Array[Int32],
  dtype : @core.DType,
  eps : Double,
) -> Unit raise {
  let bn = s290_make_bn(shape[1], gd, bd, rmd, rvd, eps, dtype)
  let slow = bn.apply(
    @tensor.Tensor::from_data(xd, shape, dtype~, requires_grad=true),
  )
  let fast = @core.no_grad(fn() raise @core.TorchError {
    bn.apply(@tensor.Tensor::from_data(xd, shape, dtype~))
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
test "s290 batch_norm eval fast path matches F32 composition bit for bit" {
  let gd = [1.25, 0.75, -0.5]
  let bd = [0.125, -0.25, 0.5]
  let rmd = [0.5, -1.5, 2.25]
  let rvd = [0.75, 2.5, 0.0625]
  let xd = Array::makei(2 * 3 * 4 * 4, i => {
    ((i * 13 % 29).to_double() - 14.0) * 0.1875
  })
  s290_compare(gd, bd, rmd, rvd, xd, [2, 3, 4, 4], @core.F32, 1.0e-5)
  s290_compare(gd, bd, rmd, rvd, xd, [2, 3, 4, 4], @core.F32, 0.0)
}

///|
test "s290 batch_norm eval fast path matches F64 and F16 compositions" {
  let gd = [1.125, 0.875, -0.25, 2.0]
  let bd = [-0.375, 0.0625, 0.75, -1.0]
  let rmd = [1.25, -0.5, 3.0, -2.5]
  let rvd = [0.5, 1.25, 4.0, 0.25]
  let x64 = Array::makei(2 * 4 * 3 * 5, i => {
    ((i * 17 % 31).to_double() - 15.0) * 0.25
  })
  s290_compare(gd, bd, rmd, rvd, x64, [2, 4, 3, 5], @core.F64, 1.0e-5)
  let x16 = Array::makei(1 * 4 * 2 * 3, i => {
    ((i * 7 % 13).to_double() - 6.0) * 0.25
  })
  s290_compare(gd, bd, rmd, rvd, x16, [1, 4, 2, 3], @core.F16, 1.0e-5)
  s290_compare(gd, bd, rmd, rvd, x16, [1, 4, 2, 3], @core.BF16, 1.0e-5)
}

///|
test "s290 batch_norm eval fast path keeps negative-variance NaN semantics" {
  let bn = s290_make_bn(
    2,
    [1.0, 1.0],
    [0.0, 0.0],
    [0.0, 0.0],
    [-4.0, 1.0],
    0.0,
    @core.F32,
  )
  let xd = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  let shape = [1, 2, 2, 2]
  let slow = bn.apply(@tensor.Tensor::from_data(xd, shape, requires_grad=true))
  let fast = @core.no_grad(fn() raise @core.TorchError {
    bn.apply(@tensor.Tensor::from_data(xd, shape))
  })
  for i in 0..<slow.numel() {
    assert_true(fast.data[i].is_nan() == slow.data[i].is_nan())
    if !slow.data[i].is_nan() {
      assert_eq(fast.data[i], slow.data[i])
    }
  }
}

///|
test "s290 batch_norm eval fast path stays a leaf on normal no-grad call" {
  let bn = BatchNorm2d::new(2)
  bn.running_mean.data[0] = 0.5
  bn.running_mean.data[1] = -0.25
  bn.running_var.data[0] = 2.0
  bn.running_var.data[1] = 0.5
  bn.train(false)
  let y = @core.no_grad(fn() raise @core.TorchError {
    bn.apply(
      @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [
        1, 2, 2, 2,
      ]),
    )
  })
  assert_false(y.requires_grad)
  assert_eq(y.graph_size(), 1)
}

///|
test "s290 batch_norm eval keeps graph and gradients on grad path" {
  let bn = BatchNorm2d::new(2)
  bn.running_mean.data[0] = 0.5
  bn.running_mean.data[1] = -0.25
  bn.running_var.data[0] = 2.0
  bn.running_var.data[1] = 0.5
  bn.train(false)
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    [1, 2, 2, 2],
    requires_grad=true,
  )
  let y = bn.apply(x)
  assert_true(y.requires_grad)
  assert_true(y.graph_size() > 1)
  @ops.sum(y).backward()
  match (x.grad, bn.gamma.grad, bn.beta.grad) {
    (Some(gx), Some(gg), Some(gb)) => {
      let mut x_norm = 0.0
      let mut g_norm = 0.0
      let mut b_norm = 0.0
      for i in 0..<gx.length() {
        x_norm = x_norm + gx[i].abs()
      }
      for i in 0..<gg.length() {
        g_norm = g_norm + gg[i].abs()
        b_norm = b_norm + gb[i].abs()
      }
      assert_true(x_norm > 0.0)
      assert_true(g_norm > 0.0)
      assert_true(b_norm > 0.0)
    }
    _ => fail("gradient missing on BatchNorm2d eval path")
  }
}

///|
test "s290 batch_norm eval empty batch and mismatch fallbacks keep old path" {
  let bn = BatchNorm2d::new(3)
  bn.train(false)
  let empty = @core.no_grad(fn() raise @core.TorchError {
    bn.apply(@tensor.Tensor::from_data([], [2, 3, 0, 4]))
  })
  assert_eq(empty.shape, [2, 3, 0, 4])
  assert_eq(empty.numel(), 0)
  let dtype_msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        bn.apply(
          @tensor.Tensor::from_data(
            Array::make(12, 0.0),
            [1, 3, 2, 2],
            dtype=@core.F64,
          ),
        )
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(dtype_msg.contains("DTypeMismatch"))
  let shape_msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        bn.apply(@tensor.Tensor::from_data(Array::make(8, 0.0), [1, 2, 2, 2]))
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(shape_msg.contains("ShapeMismatch"))
}
