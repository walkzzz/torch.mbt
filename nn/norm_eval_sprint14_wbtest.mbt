///|
/// S14: the eval path of `BatchNorm2d` and the two statements it makes.
///
/// Training mode and eval mode answer different questions, and the difference is
/// exactly the running statistics. These tests pin the contract from both sides:
/// training folds the batch into the running buffers with the configured
/// momentum, eval reads only those buffers and never the batch it is given.

///|
/// One channel, one row of `hw` values -- the smallest 4-D input the module
/// accepts, so every expected number can be written out by hand.
fn bn_input(
  first : Double,
  second : Double,
) -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data([first, second], [1, 1, 1, 2])
}

///|
test "eval mode applies the running statistics to the input it is given" {
  let bn = BatchNorm2d::new(1, eps=0.0)
  // running mean 1, running var 4 -> (x - 1) / 2.
  bn.running_mean.data[0] = 1.0
  bn.running_var.data[0] = 4.0
  bn.train(false)
  let y = bn.apply(bn_input(3.0, 5.0))
  assert_eq(y.data, [1.0, 2.0])
  // The same input through the batch statistics (mean 4, var 1) is [-1, 1]:
  // the two paths differ, so the number above is not path-independent.
  let training = BatchNorm2d::new(1, eps=0.0)
  let z = training.apply(bn_input(3.0, 5.0))
  assert_eq(z.data, [-1.0, 1.0])
}

///|
test "training folds the batch into the running buffers with the momentum" {
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=0.5)
  // Batch [2, 6]: mean 4. The forward pass normalizes with the population
  // variance (4), but the running buffer holds the unbiased reading (8) -- the
  // two are different numbers on purpose, see `nn/norm.mbt::update_running`.
  let _ = bn.apply(bn_input(2.0, 6.0))
  // 0.5 * old + 0.5 * batch, with old mean 0 and old var 1.
  assert_eq(bn.running_mean.data, [2.0])
  assert_eq(bn.running_var.data, [4.5])
  // A second identical batch moves both again, in the same direction.
  let _ = bn.apply(bn_input(2.0, 6.0))
  assert_eq(bn.running_mean.data, [3.0])
  assert_eq(bn.running_var.data, [6.25])
}

///|
test "eval output is deterministic and moves only when the buffers move" {
  let bn = BatchNorm2d::new(1, eps=0.0)
  bn.train(false)
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 1, 1, 3])
  let first = bn.apply(x)
  let second = bn.apply(x)
  assert_eq(first.data, second.data)
  // Defaults are mean 0 / var 1, so the first eval pass is the identity.
  assert_eq(first.data, [1.0, 2.0, 3.0])
  // One training pass with momentum 1.0 replaces the buffers outright.
  let other = BatchNorm2d::new(1, eps=0.0, momentum=1.0)
  other.train(false)
  other.train(true)
  let _ = other.apply(x)
  other.train(false)
  let shifted = other.apply(x)
  // Batch mean 2, population variance 2/3; the buffer holds the unbiased
  // reading, 3/2 of it = 1.0, so the eval pass is exactly (x - 2) / 1.
  let denom = 1.0
  for i, v in [1.0, 2.0, 3.0] {
    assert_true((shifted.data[i] - (v - 2.0) / denom).abs() < 1.0e-6)
  }
}

///|
test "a zero-variance channel stays finite in eval mode" {
  let bn = BatchNorm2d::new(1, eps=1.0e-5)
  bn.running_mean.data[0] = 5.0
  bn.running_var.data[0] = 0.0
  bn.train(false)
  let y = bn.apply(bn_input(5.0, 5.0))
  // 0 / sqrt(eps) is 0, not NaN: the epsilon is what makes the default safe.
  assert_eq(y.data, [0.0, 0.0])
  assert_true(!y.data[0].is_nan())
}

///|
test "layer norm is invariant in spread and flat rows collapse to beta" {
  // eps=0 so the normalised values are exactly +-1 and the spread is exactly 1.
  let sharp = LayerNorm::new(2, eps=0.0)
  let y = sharp.apply(@tensor.Tensor::from_data([1.0, 3.0], [1, 2]))
  let mean = (y.data[0] + y.data[1]) / 2.0
  let spread = (
      (y.data[0] - mean) * (y.data[0] - mean) +
      (y.data[1] - mean) * (y.data[1] - mean)
    ) /
    2.0
  assert_true(mean.abs() < 1.0e-6)
  assert_true((spread - 1.0).abs() < 1.0e-6)
  // A constant row has no spread left, so only beta (0) survives.
  let ln = LayerNorm::new(2, eps=1.0e-5)
  let flat = ln.apply(@tensor.Tensor::from_data([0.5, 0.5], [1, 2]))
  assert_eq(flat.data, [0.0, 0.0])
}

///|
test "training flags reach BatchNorm2d through Sequential" {
  // The user-facing path is `Sequential.set_training`, not `bn.train`: this test
  // exists so the eval branch above is exercised the way a model reaches it.
  let bn = BatchNorm2d::new(1, eps=0.0)
  bn.running_mean.data[0] = 1.0
  bn.running_var.data[0] = 4.0
  let seq = Sequential::new([bn])
  let s : &Module = seq
  s.set_training(false)
  let y = seq.apply(bn_input(3.0, 5.0))
  assert_eq(y.data, [1.0, 2.0])
  // Back to training: the same call now normalises by the batch statistics.
  s.set_training(true)
  let z = seq.apply(bn_input(3.0, 5.0))
  assert_eq(z.data, [-1.0, 1.0])
}

///|
test "module metadata names both normalisations and lists their parameters" {
  let bn = BatchNorm2d::new(2)
  let ln = LayerNorm::new(3)
  let m : &Module = bn
  assert_eq(m.name(), "BatchNorm2d")
  assert_eq(m.parameters().length(), 2)
  let n : &Module = ln
  assert_eq(n.name(), "LayerNorm")
  assert_eq(n.parameters().length(), 2)
  // LayerNorm has no running state, so the flag is accepted and ignored.
  n.set_training(false)
}
