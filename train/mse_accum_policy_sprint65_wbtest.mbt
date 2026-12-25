///|
/// S65: the two remaining arms of `on_nonfinite` on the MSE accumulator.
///
/// `train_epoch_mse_accum` is the regression twin of `train_epoch_accum`. When
/// the policy was introduced (0.1.222) its `SkipBatch` arm was pinned by
/// `nonfinite_policy_sprint74_wbtest.mbt`; the default `Step` arm and the
/// `ZeroGrads` arm were never entered by any test, because every other MSE
/// accumulation test runs on finite data. Both are one line, both are decided in
/// the same `match`, and getting either one wrong has no symptom on a clean run:
///   * `Step` must keep the old behaviour -- the step is taken and `w - lr * inf`
///     is `-inf` (the weights are gone, and the caller asked for that);
///   * `ZeroGrads` must take the step but apply a zero gradient, leaving the
///     weights untouched while the batch still counts.
///
/// The third test is the quiet claim those two rest on: on finite data
/// `ZeroGrads` is a no-op, so it must land on exactly the parameters and the
/// exact report the default run lands on.
///
/// Overflow construction is the S74 one at box level -- `overflowing_mse()` feeds
/// rows of `1e39`, which f32 storage saturates to `inf`, so prediction, loss and
/// gradient are all `inf`, and the gradient norm that `on_nonfinite` inspects is
/// `inf` too.

///|
test "MSE accumulation steps into -infinity by default" {
  let layer = unit_line(65)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let (inputs, targets) = overflowing_mse()
  let report = train_epoch_mse_accum(
    layer,
    opt,
    inputs,
    targets,
    batch_size=4,
    micro_batch=2,
  )
  // The default keeps the old behaviour: the step is taken and the batch counts.
  assert_eq(report.batches(), 1)
  assert_eq(report.skipped(), 0)
  assert_eq(report.slices(), 2)
  assert_eq(report.samples(), 4)
  // `1 - 0.5 * inf` is `-inf`: the weight is gone, and that is what was asked for.
  let w = layer.weight().data[0]
  assert_true(w.is_inf())
  assert_true(w < 0.0)
}

///|
test "MSE accumulation keeps the batch but zeroes the gradient on ZeroGrads" {
  let layer = unit_line(66)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let (inputs, targets) = overflowing_mse()
  let report = train_epoch_mse_accum(
    layer,
    opt,
    inputs,
    targets,
    batch_size=4,
    micro_batch=2,
    on_nonfinite=NonfiniteGrad::ZeroGrads,
  )
  // The step happened and the batch counts: its loss was real, only its
  // gradient was not usable.
  assert_eq(report.batches(), 1)
  assert_eq(report.skipped(), 0)
  assert_eq(report.slices(), 2)
  assert_eq(report.samples(), 4)
  // A zero gradient times any learning rate moves nothing.
  assert_eq(layer.weight().data[0], 1.0)
}

///|
test "ZeroGrads is a no-op on a finite MSE accumulation epoch" {
  let finite_x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [4, 1])
  let finite_y = @tensor.Tensor::from_data([2.0, 4.0, 6.0, 8.0], [4, 1])
  let stepped = @nn.Linear::new(1, 1, seed=67)
  let zeroed = @nn.Linear::new(1, 1, seed=67)
  let stepped_mod : &@nn.Module = stepped
  let zeroed_mod : &@nn.Module = zeroed
  let opt_a = @optim.SGD::new(stepped_mod.parameters(), 0.1)
  let opt_b = @optim.SGD::new(zeroed_mod.parameters(), 0.1)
  let a = train_epoch_mse_accum(
    stepped,
    opt_a,
    finite_x,
    finite_y,
    batch_size=4,
    micro_batch=2,
  )
  let b = train_epoch_mse_accum(
    zeroed,
    opt_b,
    finite_x,
    finite_y,
    batch_size=4,
    micro_batch=2,
    on_nonfinite=NonfiniteGrad::ZeroGrads,
  )
  assert_eq(a.batches(), 1)
  assert_eq(b.batches(), 1)
  assert_eq(a.skipped(), 0)
  assert_eq(b.skipped(), 0)
  assert_eq(a.loss(), b.loss())
  assert_eq(a.samples(), b.samples())
  assert_eq(a.slices(), b.slices())
  // Same seed, same data, same steps: the parameters must be bit-identical.
  assert_eq(
    accum_param_gap(stepped_mod.parameters(), zeroed_mod.parameters()),
    0.0,
  )
}
