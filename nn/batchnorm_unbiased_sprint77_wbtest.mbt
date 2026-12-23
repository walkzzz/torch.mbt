///|
/// S77: `BatchNorm2d` folded the *population* variance into `running_var`.
///
/// A batch norm layer computes two different variances from the same numbers and
/// they are not interchangeable:
///
/// - the **normalization** variance divides by `count` (biased). That is right:
///   the batch being normalized is the whole population for the purpose of that
///   step, and dividing by `count - 1` would make the output depend on how many
///   samples happened to share the batch.
/// - the **running estimate** is supposed to be an unbiased estimate of the
///   population variance, so it divides by `count - 1`, exactly as
///   `torch.nn.BatchNorm2d` documents ("the running estimates are computed using
///   the unbiased variance estimate").
///
/// `nn/norm.mbt::update_running` computed one number and used it for both: it
/// folded `accs / count` into `running_var`. The drift is not cosmetic -- `eval`
/// normalizes by `sqrt(running_var + eps)`, so every eval-mode activation comes
/// out inflated by `sqrt(count / (count - 1))` relative to training mode: 41% at
/// `count = 2`, 3.3% at `count = 16`, 0.2% at `count = 256`. A model whose
/// evaluation batch is small is normalized by a different statistic than the one
/// it was trained with, and nothing in the API says so.
///
/// The second half is `count == 1`: dividing by `count - 1` would be `0 / 0`, so
/// there is no unbiased estimate at all. Folding the biased `0` in asserts "this
/// channel has no spread", which is not what one sample says, and it drags
/// `running_var` toward zero -- the direction that blows eval activations up.
/// The reference implementation refuses the whole batch in that case; here the
/// layer keeps training, so the honest thing is to fold the mean and leave the
/// variance alone rather than write a number the batch does not contain.

///|
test "running_var folds the unbiased variance, not the population one" {
  // Two values: mean 4, population variance 1, unbiased variance 2.
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=1.0)
  let x = @tensor.Tensor::from_data([3.0, 5.0], [1, 1, 1, 2])
  ignore(bn.apply(x))
  assert_eq(bn.running_mean.data, [4.0])
  assert_eq(bn.running_var.data, [2.0])
}

///|
test "eval mode divides by the unbiased denominator it now stores" {
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=1.0)
  ignore(bn.apply(@tensor.Tensor::from_data([3.0, 5.0], [1, 1, 1, 2])))
  bn.train(false)
  let y = bn.apply(@tensor.Tensor::from_data([3.0, 5.0], [1, 1, 1, 2]))
  let inv = 1.0 / 2.0.sqrt()
  assert_true((y.data[0] - -inv).abs() < 1.0e-6)
  assert_true((y.data[1] - inv).abs() < 1.0e-6)
}

///|
test "momentum blends the unbiased estimate into the old one" {
  // Old running_var is 1.0; the batch's unbiased variance is 2.0.
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=0.5)
  ignore(bn.apply(@tensor.Tensor::from_data([3.0, 5.0], [1, 1, 1, 2])))
  assert_eq(bn.running_var.data, [1.5])
}

///|
test "a single value per channel folds the mean and leaves the variance alone" {
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=1.0)
  let x = @tensor.Tensor::from_data([7.0], [1, 1, 1, 1])
  ignore(bn.apply(x))
  assert_eq(bn.running_mean.data, [7.0])
  // Was 0.0: folding a variance that the batch cannot support.
  assert_eq(bn.running_var.data, [1.0])
}

///|
test "the biased and unbiased readings really are different numbers" {
  // [1, 2, 3, 4]: mean 2.5, acc = 5.0, population 1.25, unbiased 5/3.
  let bn = BatchNorm2d::new(1, eps=0.0, momentum=1.0)
  ignore(
    bn.apply(@tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [1, 1, 1, 4])),
  )
  assert_true((bn.running_var.data[0] - 5.0 / 3.0).abs() < 1.0e-2)
  assert_true((bn.running_var.data[0] - 1.25).abs() > 0.1)
}
