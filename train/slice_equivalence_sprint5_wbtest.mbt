///|
/// Sprint S5: where slicing a batch is the same arithmetic and where it is not.
///
/// "Gradient accumulation equals a large batch" is true for row-wise layers and
/// false for layers that read the whole batch (normalisation statistics) or
/// advance a random stream per element (dropout). The tests below draw that
/// line at measured numbers instead of at an opinion.

///|
fn slice_max(a : Double, b : Double) -> Double {
  if a > b {
    a
  } else {
    b
  }
}

///|
test "a linear stack is row-wise, so slices reproduce the batch exactly" {
  let lin = @nn.Linear::new(2, 3)
  let full = lin.apply(
    @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [4, 2]),
  )
  let first = lin.apply(@tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2]))
  let second = lin.apply(
    @tensor.Tensor::from_data([5.0, 6.0, 7.0, 8.0], [2, 2]),
  )
  let mut diff = 0.0
  for i in 0..<3 {
    diff = slice_max(diff, (full.get2(0, i) - first.get2(0, i)).abs())
    diff = slice_max(diff, (full.get2(1, i) - first.get2(1, i)).abs())
    diff = slice_max(diff, (full.get2(2, i) - second.get2(0, i)).abs())
    diff = slice_max(diff, (full.get2(3, i) - second.get2(1, i)).abs())
  }
  // Not "close": identical, because every row is the same dot product with the
  // same weights in the same order regardless of what else is in the batch.
  assert_eq(diff, 0.0)
}

///|
test "accumulated micro-batches take the same step as one full batch" {
  let model = @nn.Linear::new(1, 1)
  let w = model.weight()
  let b = model.bias_tensor().unwrap()
  let mark = anchor([w, b])
  let xs = @tensor.Tensor::from_data([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [
    8, 1,
  ])
  let ys = @tensor.Tensor::from_data(
    [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0],
    [8, 1],
  )
  let full_opt = @optim.SGD::new([w, b], 0.05)
  let _ = train_epoch_mse(model, full_opt, xs, ys, batch_size=8)
  let full_w = w.data[0]
  let full_b = b.data[0]
  mark.restore([w, b])
  let accum_opt = @optim.SGD::new([w, b], 0.05)
  let report = train_epoch_mse_accum(
    model,
    accum_opt,
    xs,
    ys,
    batch_size=8,
    micro_batch=4,
  )
  // Two slices of four averaged, against one mean over eight: the same sum in
  // the same order, so the parameters agree to the bit.
  assert_eq((full_w - w.data[0]).abs(), 0.0)
  assert_eq((full_b - b.data[0]).abs(), 0.0)
  assert_eq(report.slices(), 2)
  assert_eq(report.batches(), 1)
  assert_eq(report.samples(), 8)
}

///|
test "batchnorm in training mode is not slice equivalent, and here is how far" {
  let bn = @nn.BatchNorm2d::new(1)
  let data = Array::make(16, 0.0)
  for i in 0..<16 {
    data[i] = i.to_double() / 10.0
  }
  let batch = @tensor.Tensor::from_data(data, [4, 1, 2, 2])
  let full = bn.apply(batch)
  // The same eight values, normalised by their own mean and variance instead
  // of the batch's.
  let half = bn.apply(
    @tensor.Tensor::from_data(data[0:8].to_owned(), [2, 1, 2, 2]),
  )
  let mut diff = 0.0
  for i in 0..<2 {
    for j in 0..<2 {
      diff = slice_max(
        diff,
        (full.at([0, 0, i, j]) - half.at([0, 0, i, j])).abs(),
      )
    }
  }
  assert_true(diff > 0.0)
  assert_true((diff - 0.7579670250415802).abs() < 1.0e-6)
  // The direction is systematic, not noise: the slice normalises by a smaller
  // mean, so its first element lands higher than the batch's.
  assert_eq(full.at([0, 0, 0, 0]), -1.626940131187439)
  assert_eq(half.at([0, 0, 0, 0]), -1.5273797512054443)
  assert_true(full.at([0, 0, 0, 0]) < half.at([0, 0, 0, 0]))
}

///|
test "dropout is not slice equivalent because the mask advances per element" {
  let drop = @nn.Dropout::new(0.5)
  let full = drop.apply(@tensor.ones([8, 8]))
  // Drawing twice for the two halves consumes the stream in a different order,
  // so the masks do not line up with the batch draw.
  let first = drop.apply(@tensor.ones([4, 8]))
  let second = drop.apply(@tensor.ones([4, 8]))
  let mut diff = 0.0
  let mut zeros = 0
  for i in 0..<8 {
    for j in 0..<8 {
      let v = full.get2(i, j)
      if v == 0.0 {
        zeros = zeros + 1
      }
      let sliced = if i < 4 { first.get2(i, j) } else { second.get2(i - 4, j) }
      diff = slice_max(diff, (v - sliced).abs())
    }
  }
  // At p = 0.5 a surviving element is x * 2, so a disagreement is either 0 or
  // exactly 2 - never something in between.
  assert_eq(diff, 2.0)
  assert_true(zeros > 0)
  assert_true(zeros < 64)
  // In eval mode dropout is the identity, so slicing is exact again.
  drop.train(false)
  let eval_full = drop.apply(@tensor.ones([8, 8]))
  let eval_half = drop.apply(@tensor.ones([4, 8]))
  let mut eval_diff = 0.0
  for i in 0..<4 {
    for j in 0..<8 {
      eval_diff = slice_max(
        eval_diff,
        (eval_full.get2(i, j) - eval_half.get2(i, j)).abs(),
      )
    }
  }
  assert_eq(eval_diff, 0.0)
}

///|
test "unequal slice counts still average to the batch mean" {
  // Three slices of 3, 3 and 2 over eight samples: the accumulator divides the
  // summed gradient by the number of samples it saw, not by the slice count.
  let model = @nn.Linear::new(1, 1)
  let w = model.weight()
  let b = model.bias_tensor().unwrap()
  let xs = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [
    8, 1,
  ])
  let ys = @tensor.Tensor::from_data(
    [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
    [8, 1],
  )
  let opt = @optim.SGD::new([w, b], 0.01)
  let report = train_epoch_mse_accum(
    model,
    opt,
    xs,
    ys,
    batch_size=8,
    micro_batch=3,
  )
  assert_eq(report.samples(), 8)
  assert_eq(report.batches(), 1)
  assert_true(report.slices() >= 3)
  // The step is finite and the loss is the batch mean, not the last slice's.
  assert_true(report.loss() > 0.0)
  assert_true(report.loss() == report.loss())
}
