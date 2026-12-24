///|
/// S81: an empty batch folded `NaN` into the running mean.
///
/// `nn/norm.mbt::update_running` divides the per-channel sum by
/// `count = N * H * W`. An empty batch has `count == 0`, and `0.0 / 0.0` is
/// `NaN` -- not "nothing", not "zero", but a number that then goes through the
/// momentum blend:
///
/// ```
/// running_mean[c] = cast_value((1 - momentum) * running_mean[c] + momentum * NaN)
///                 = NaN
/// ```
///
/// `cast_value(NaN)` is `NaN` for every dtype, so the blend is a one-way
/// injection: once a single empty batch has been seen, `running_mean` is
/// poisoned for the rest of the process. `running_var` is untouched (the
/// `count > 1` branch is simply not taken), so the layer keeps a plausible
/// variance next to a mean that is not a number -- and `eval` mode, which reads
/// both, normalizes every activation to `NaN`.
///
/// This is the same statement as S77's `count == 1` case, one step further:
/// **a batch with no samples says nothing about the statistics**, so the only
/// honest fold is no fold. S77 chose "fold the mean, leave the variance alone"
/// because one sample *does* pin the mean; zero samples pin neither, so `count
/// == 0` must return before either running value is written.
///
/// Empty batches are not exotic: a data loader whose last chunk is empty, a
/// filter that removed every row, `[N, C, 0, W]` handed to a sequence model.
/// Before 0.1.230 the training step still succeeded and returned an empty
/// tensor, so nothing pointed at the poisoned layer until the next eval pass.

///|
test "an empty batch folds nothing into the running mean" {
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=0.5)
  ignore(bn.apply(@tensor.zeros([0, 1, 1, 2])))
  // Was NaN: `0.0 / 0.0` blended into a mean that had no samples behind it.
  assert_eq(bn.running_mean.data, [0.0])
  assert_eq(bn.running_var.data, [1.0])
}

///|
test "an empty batch does not poison a later eval pass" {
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=1.0)
  // One real batch: mean 2, unbiased variance 2.
  ignore(bn.apply(@tensor.Tensor::from_data([1.0, 3.0], [1, 1, 1, 2])))
  ignore(bn.apply(@tensor.zeros([0, 1, 1, 2])))
  bn.train(false)
  let y = bn.apply(@tensor.Tensor::from_data([1.0, 3.0], [1, 1, 1, 2]))
  let inv = 1.0 / 2.0.sqrt()
  assert_true((y.data[0] - -inv).abs() < 1.0e-6)
  assert_true((y.data[1] - inv).abs() < 1.0e-6)
}

///|
test "an empty channel extent is the same emptiness" {
  // `N = 1, H = 0`: `count` is zero again, through the other factor.
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=1.0)
  ignore(bn.apply(@tensor.zeros([1, 1, 0, 2])))
  assert_eq(bn.running_mean.data, [0.0])
  assert_eq(bn.running_var.data, [1.0])
}

///|
test "a non-empty batch still folds, so the guard is not a blanket" {
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=1.0)
  ignore(bn.apply(@tensor.Tensor::from_data([1.0, 3.0], [1, 1, 1, 2])))
  assert_eq(bn.running_mean.data, [2.0])
  assert_eq(bn.running_var.data, [2.0])
}
