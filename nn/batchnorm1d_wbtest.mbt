///|
/// Channel-wise mean and variance over `N * L` for a `[N, C, L]` tensor,
/// computed the slow obvious way so the layer has something independent to be
/// measured against.

///|
/// Channel statistics of a `[N, C, L]` input.
///
/// The forward pass normalizes with the **biased** variance (`count`), while the
/// running buffer holds the **unbiased** one (`count - 1`). Both readings come
/// from the same sums, so the helper computes them here and the caller says
/// which one it is comparing against -- `unbiased=false` for the batch
/// statistics the output is built from, the default for the running buffers.
/// See `nn/norm.mbt::update_running`.
fn channel_stats(
  x : @tensor.Tensor,
  unbiased~ : Bool = true,
) -> (Array[Double], Array[Double]) {
  let n = x.shape[0]
  let c = x.shape[1]
  let l = x.shape[2]
  let count = (n * l).to_double()
  let mean : Array[Double] = Array::make(c, 0.0)
  for ni in 0..<n {
    for ci in 0..<c {
      for li in 0..<l {
        mean[ci] = mean[ci] + x.data[(ni * c + ci) * l + li]
      }
    }
  }
  for ci in 0..<c {
    mean[ci] = mean[ci] / count
  }
  let var_ : Array[Double] = Array::make(c, 0.0)
  for ni in 0..<n {
    for ci in 0..<c {
      for li in 0..<l {
        let d = x.data[(ni * c + ci) * l + li] - mean[ci]
        var_[ci] = var_[ci] + d * d
      }
    }
  }
  for ci in 0..<c {
    var_[ci] = var_[ci] / (if unbiased { count - 1.0 } else { count })
  }
  (mean, var_)
}

///|
test "batch norm 1d normalises each channel over N and L" {
  let n = 2
  let c = 3
  let l = 4
  let x = @tensor.Tensor::from_data(
    Array::makei(n * c * l, i => i.to_double() * 0.25 - 1.0),
    [n, c, l],
    dtype=@core.DType::F32,
    device=@core.CPU,
  )
  let bn = BatchNorm1d::new(c)
  let y = bn.apply(x)
  assert_eq(y.shape, [n, c, l])
  let (mean, var_) = channel_stats(x, unbiased=false)
  let eps = 1.0e-5
  // gamma is one and beta is zero at construction, so the expected output is
  // the textbook expression with no free parameters to reason about.
  for ni in 0..<n {
    for ci in 0..<c {
      for li in 0..<l {
        let idx = (ni * c + ci) * l + li
        let expected = (x.data[idx] - mean[ci]) / (var_[ci] + eps).sqrt()
        assert_true((y.data[idx] - expected).abs() < 1.0e-6)
      }
    }
  }
}

///|
test "batch norm 1d is the 2d kernel with a length-one height" {
  // The delegation is the design: if these two ever disagree, the reshape
  // round trip is lying about the layout.
  let x = @tensor.Tensor::from_data(
    Array::makei(2 * 3 * 5, i => (i.to_double() - 7.0) * 0.5),
    [2, 3, 5],
    dtype=@core.DType::F32,
    device=@core.CPU,
  )
  let bn1 = BatchNorm1d::new(3)
  let bn2 = BatchNorm2d::new(3)
  let a = bn1.apply(x)
  let b = bn2.apply(x.reshape([2, 3, 1, 5])).reshape([2, 3, 5])
  assert_true(a.allclose(b, atol=1.0e-7, rtol=1.0e-7))
}

///|
test "a rank-2 input is normalised over the batch axis" {
  let x = @tensor.Tensor::from_data(
    [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
    [4, 2],
    dtype=@core.DType::F32,
    device=@core.CPU,
  )
  let bn = BatchNorm1d::new(2)
  let y = bn.apply(x)
  assert_eq(y.shape, [4, 2])
  // Column means are 2.5 and 25; the output must be centred on zero per
  // column, which is the rank-2 statement of the same rule.
  let mut sum0 = 0.0
  let mut sum1 = 0.0
  for i in 0..<4 {
    sum0 = sum0 + y.data[2 * i]
    sum1 = sum1 + y.data[2 * i + 1]
  }
  assert_true(sum0.abs() < 1.0e-5)
  assert_true(sum1.abs() < 1.0e-5)
}

///|
test "the first batch moves the running statistics by the momentum" {
  let x = @tensor.Tensor::from_data(
    Array::makei(2 * 2 * 3, i => i.to_double()),
    [2, 2, 3],
    dtype=@core.DType::F32,
    device=@core.CPU,
  )
  let bn = BatchNorm1d::new(2, momentum=0.1)
  // Running stats start at mean 0, var 1, so after one batch they are
  // (1 - m) * old + m * batch, i.e. exactly m times the batch value for the
  // mean and 1 - m + m * var for the variance.
  let (mean, var_) = channel_stats(x)
  ignore(bn.apply(x))
  let stats = bn.running_stats()
  for ci in 0..<2 {
    assert_true((stats[0].data[ci] - 0.1 * mean[ci]).abs() < 1.0e-6)
    let expected_var = 0.9 * 1.0 + 0.1 * var_[ci]
    assert_true((stats[1].data[ci] - expected_var).abs() < 1.0e-6)
  }
}

///|
test "eval mode reads the running statistics instead of the batch" {
  let x = @tensor.Tensor::from_data(
    Array::makei(2 * 2 * 2, i => i.to_double() * 0.5 + 1.0),
    [2, 2, 2],
    dtype=@core.DType::F32,
    device=@core.CPU,
  )
  let bn = BatchNorm1d::new(2)
  ignore(bn.apply(x))
  bn.train(false)
  assert_true(!bn.is_training())
  let stats = bn.running_stats()
  let rm = stats[0].data
  let rv = stats[1].data
  let out = bn.apply(x)
  for ni in 0..<2 {
    for ci in 0..<2 {
      for li in 0..<2 {
        let idx = (ni * 2 + ci) * 2 + li
        let expected = (x.data[idx] - rm[ci]) / (rv[ci] + 1.0e-5).sqrt()
        assert_true((out.data[idx] - expected).abs() < 1.0e-6)
      }
    }
  }
  // Eval mode must not touch the statistics it just read.
  let after = bn.running_stats()
  assert_true(after[0].data[0] == rm[0])
  assert_true(after[1].data[1] == rv[1])
}

///|
test "batch norm 1d refuses a rank it has no layout for" {
  let bn = BatchNorm1d::new(3)
  let mut rank_message = ""
  ignore(bn.apply(@tensor.randn([3], seed=41))) catch {
    @core.ShapeMismatch(m) => rank_message = m
    _ => ()
  }
  assert_true(
    rank_message == "BatchNorm1d expects [N, C] or [N, C, L], got [3]",
  )
  let mut channel_message = ""
  ignore(bn.apply(@tensor.randn([2, 4], seed=42))) catch {
    @core.ShapeMismatch(m) => channel_message = m
    _ => ()
  }
  assert_true(channel_message == "BatchNorm1d expects C=3, got [2, 4]")
}

///|
test "batch norm 1d exposes two parameters and no running statistics" {
  let bn = BatchNorm1d::new(5)
  let m : &Module = bn
  assert_eq(bn.num_features(), 5)
  assert_true(m.name() == "BatchNorm1d")
  let params = m.parameters()
  // gamma and beta are learned; the running pair is not, and must stay out of
  // the optimizer's hands.
  assert_eq(params.length(), 2)
  assert_eq(params[0].shape, [5])
  assert_eq(params[1].shape, [5])
  assert_eq(bn.affine().length(), 2)
  // The trait switch and the direct one are the same state.
  m.set_training(false)
  assert_true(!bn.is_training())
  bn.train(true)
  assert_true(bn.is_training())
}
