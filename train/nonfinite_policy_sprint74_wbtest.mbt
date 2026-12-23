///|
/// S74: the drivers used to throw away the number `clip_grad_norm` returned.
///
/// A batch can overflow in the backward pass -- f32 storage saturates at `3.4e38`,
/// so `mean((1e20)^2)` is `inf` and the gradient it produces is `inf` too. Through
/// 0.1.222 every driver did `ignore(clip_grad_norm(params, clip_norm))` and stepped
/// anyway: `w - lr * inf` is `-inf`, and nothing after that batch can recover. The
/// `fit` wrappers went further and raised, because `History::append` refuses a
/// non-finite loss -- the run died at the reporting step, several frames away from
/// the gradient that caused it.
///
/// `on_nonfinite` makes the decision explicit and keeps the old behaviour as the
/// default, so nothing a caller does today changes silently. These tests pin the
/// three answers, on the four drivers and through one `fit`:
///
/// | `on_nonfinite` | step taken | weights | batch in report |
/// |---|---|---|---|
/// | `Step` (default) | yes | poisoned | yes |
/// | `SkipBatch` | no | untouched | no (`skipped` counts it) |
/// | `ZeroGrads` | yes | untouched by the gradient | yes |

///|
/// A `1 -> 1` layer with weight exactly `1.0`, so `pred = x` and the numbers in
/// these tests are the ones written in the test.
fn unit_line(seed : Int32) -> @nn.Linear raise @core.TorchError {
  let layer = @nn.Linear::new(1, 1, bias=false, seed~)
  layer.weight().data[0] = 1.0
  layer
}

///|
/// Four rows of `1e39`: past f32's `3.4e38`, so storage saturates it to `inf` and the
/// whole forward pass runs in `inf` -- prediction `inf`, gradient `inf`, norm `inf`.
///
/// The distinction is worth keeping in the test: `1e20` would give a loss of `1e40`
/// (also `inf` once stored) while the *gradient* stays `2e40`, a perfectly finite
/// `Double`. An infinite loss is a reason to look at the batch; an infinite gradient
/// is the thing that cannot be stepped. Only the second one is `on_nonfinite`'s job.
fn overflowing_mse() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let inputs = @tensor.Tensor::from_data([1.0e39, 1.0e39, 1.0e39, 1.0e39], [
    4, 1,
  ])
  let targets = @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0], [4, 1])
  (inputs, targets)
}

///|
test "an overflowing batch is dropped on request and leaves the weights alone" {
  let layer = unit_line(11)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let (inputs, targets) = overflowing_mse()
  let report = train_epoch_mse(
    layer,
    opt,
    inputs,
    targets,
    batch_size=4,
    on_nonfinite=NonfiniteGrad::SkipBatch,
  )
  // No step means no batch: the report describes what was applied, not what was read.
  assert_eq(report.batches(), 0)
  assert_eq(report.skipped(), 1)
  assert_eq(report.samples(), 0)
  assert_eq(report.loss(), 0.0)
  // The weight is bit-identical to where it started -- the whole point.
  assert_eq(layer.weight().data[0], 1.0)
}

///|
/// The behaviour that was there before, kept as the default so that no existing
/// caller changes under them. This test is the record of why the parameter exists.
test "the default still steps on a non-finite gradient" {
  let layer = unit_line(12)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let (inputs, targets) = overflowing_mse()
  let report = train_epoch_mse(layer, opt, inputs, targets, batch_size=4)
  assert_eq(report.batches(), 1)
  assert_eq(report.skipped(), 0)
  // `1 - 0.5 * inf` is `-inf`: the weight is gone, and every later step keeps it gone.
  assert_true(layer.weight().data[0].is_inf())
}

///|
test "zeroing the gradient keeps the batch in the report but out of the weights" {
  let layer = unit_line(13)
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let (inputs, targets) = overflowing_mse()
  let report = train_epoch_mse(
    layer,
    opt,
    inputs,
    targets,
    batch_size=4,
    on_nonfinite=NonfiniteGrad::ZeroGrads,
  )
  // The step happened and the batch counts -- its loss was real, only its gradient
  // was not usable.
  assert_eq(report.batches(), 1)
  assert_eq(report.skipped(), 0)
  assert_eq(report.samples(), 4)
  assert_true(report.loss().is_inf())
  // A zero gradient times a zero momentum buffer moves nothing.
  assert_eq(layer.weight().data[0], 1.0)
}

///|
/// The same guard on the cross-entropy driver, where the overflow arrives as `inf`
/// features rather than a squared loss: `1e39` saturates to `inf` on storage, the
/// logits are `inf`, `softmax` turns that into `NaN`, and the gradient is `NaN`
/// rather than `inf` -- the policy has to catch both.
test "the cross-entropy driver drops a batch whose gradient is NaN" {
  let layer = @nn.Linear::new(1, 2, bias=false, seed=14)
  layer.weight().data[0] = 1.0
  layer.weight().data[1] = 1.0
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  let inputs = @tensor.Tensor::from_data([1.0e39, 1.0e39], [2, 1])
  let targets = @tensor.Tensor::from_data([0, 1], [2], dtype=@core.DType::I32)
  let report = train_epoch(
    layer,
    opt,
    inputs,
    targets,
    batch_size=2,
    on_nonfinite=NonfiniteGrad::SkipBatch,
  )
  assert_eq(report.batches(), 0)
  assert_eq(report.skipped(), 1)
  assert_eq(layer.weight().data[0], 1.0)
  assert_eq(layer.weight().data[1], 1.0)
}

///|
/// Accumulate-then-step takes the decision once per *logical* batch, after the last
/// slice -- the same place clipping happens. A skipped batch was still forwarded, so
/// its slices are counted and its batch is not.
test "accumulate-then-step drops the whole logical batch, not one slice of it" {
  let layer = unit_line(15)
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
    on_nonfinite=NonfiniteGrad::SkipBatch,
  )
  assert_eq(report.batches(), 0)
  assert_eq(report.skipped(), 1)
  assert_eq(report.slices(), 2)
  assert_eq(layer.weight().data[0], 1.0)
}

///|
/// The flag form is what a CLI or a config file carries, so it round-trips -- and a
/// typo is `None`, not the default. Falling back silently would leave an operator
/// believing a run was protected when it was not.
test "the policy round-trips through its flag name and rejects typos" {
  assert_eq(NonfiniteGrad::Step.name(), "step")
  assert_eq(NonfiniteGrad::SkipBatch.name(), "skip-batch")
  assert_eq(NonfiniteGrad::ZeroGrads.name(), "zero-grads")
  for
    policy in [
      NonfiniteGrad::Step,
      NonfiniteGrad::SkipBatch,
      NonfiniteGrad::ZeroGrads,
    ] {
    let back = NonfiniteGrad::from_name(policy.name())
    assert_true(back is Some(p) && p.name() == policy.name())
  }
  assert_true(NonfiniteGrad::from_name("skip") is None)
  assert_true(NonfiniteGrad::from_name("") is None)
  assert_true(NonfiniteGrad::from_name("STEP") is None)
}

///|
/// End to end: before this parameter, `fit` on an overflowing epoch died at the
/// reporting step --
/// `IoError: history row 0 has a non-finite loss` -- the gradient poisoned the
/// weights and the error surfaced several frames away from the cause. With
/// `SkipBatch` the epoch completes, records the zero it applied, and says how many
/// batches it dropped.
test "fit survives an overflowing epoch instead of dying at the history append" {
  let layer = @nn.Linear::new(1, 2, bias=false, seed=16)
  layer.weight().data[0] = 1.0
  layer.weight().data[1] = 1.0
  let as_module : &@nn.Module = layer
  let opt = @optim.SGD::new(as_module.parameters(), 0.5)
  // `1e39` saturates to `inf` on storage, so the logits are `inf`, the loss is `NaN`
  // and `History::append` refuses it -- that refusal is the error this parameter turns
  // into a decision. (`unit_line` would not do here: one class makes `cross_entropy`
  // identically zero and there is nothing to overflow.)
  let inputs = @tensor.Tensor::from_data([1.0e39, 1.0e39], [2, 1])
  let targets = @tensor.Tensor::from_data([0, 1], [2], dtype=@core.DType::I32)
  let curve = fit(
    layer,
    opt,
    inputs,
    targets,
    epochs=1,
    batch_size=2,
    on_nonfinite=NonfiniteGrad::SkipBatch,
  )
  assert_eq(curve.length(), 1)
  assert_eq(curve.loss_at(0), 0.0)
  assert_eq(layer.weight().data[0], 1.0)
}
