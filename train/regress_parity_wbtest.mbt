///|
/// The regression path, checked against numbers that were written down.
///
/// Every test in this repository runs on four backends (`moon test --target all`),
/// so an assertion on a concrete value is also a cross-backend assertion: if the
/// wasm build ordered its additions differently, or if a fused kernel rounded where
/// the reference did not, the value would move and this test would be the one to
/// notice. That is why the tolerance is tight instead of generous.
///
/// The five numbers below are the per-epoch mean squared error of the same seeded
/// run, measured on the reference backend and then frozen here.
fn parity_data() -> (@tensor.Tensor, @tensor.Tensor) raise {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<16 {
    let a = (i % 5).to_double() / 4.0 - 0.5
    let b = (i % 3).to_double() / 3.0 - 0.3
    xs.push(a)
    xs.push(b)
    ys.push(2.0 * a - 1.5 * b + 0.25)
  }
  let inputs = @tensor.Tensor::from_data(xs, [16, 2])
  let targets = @tensor.Tensor::from_data(ys, [16, 1])
  (inputs, targets)
}

///|
/// Five epochs of the same seeded run, returned as the losses it reported.
fn five_epochs(
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
) -> Array[Double] raise {
  let model : &@nn.Module = @nn.Linear::new(2, 1, seed=1010)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  let out : Array[Double] = []
  for e in 0..<5 {
    let report = train_epoch_mse(
      model,
      optimizer,
      inputs,
      targets,
      batch_size=16,
      epoch=e,
    )
    out.push(report.loss())
  }
  out
}

///|
/// Two independent runs from the same seed produce the same losses to the last bit:
/// nothing in the driver reads a clock, a global RNG, or an iteration order that
/// depends on hash layout.
test "the same regression run repeats bit for bit" {
  let (inputs, targets) = parity_data()
  let first = five_epochs(inputs, targets)
  let second = five_epochs(inputs, targets)
  assert_eq(first.length(), 5)
  for i in 0..<5 {
    assert_true(first[i] == second[i])
  }
  // And it really trained: five epochs of SGD at 0.1 move the loss every time.
  for i in 1..<5 {
    assert_true(first[i] < first[i - 1])
  }
}

///|
/// The frozen values. A drift here means the arithmetic changed, not that the data
/// did -- the data is generated inside the test.
test "the regression losses land on their recorded values" {
  let (inputs, targets) = parity_data()
  let losses = five_epochs(inputs, targets)
  let expected : Array[Double] = [
    1.1265908479690552, 0.9943812489509583, 0.8974871635437012, 0.8237684965133667,
    0.7654313445091248,
  ]
  for i in 0..<5 {
    let gap = losses[i] - expected[i]
    let size = if gap < 0.0 { -gap } else { gap }
    assert_true(size < 1.0e-6)
  }
  let model : &@nn.Module = @nn.Linear::new(2, 1, seed=1010)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  for e in 0..<5 {
    ignore(
      train_epoch_mse(model, optimizer, inputs, targets, batch_size=16, epoch=e),
    )
  }
  let report = evaluate_regression(model, inputs, targets, batch_size=16)
  assert_true(report.mse() - 0.7174630918653166 < 1.0e-6)
  assert_true(0.7174630918653166 - report.mse() < 1.0e-6)
  // Five epochs is not a fit: the predictions are still worse than the mean.
  assert_true(report.r2() < 0.0)
}
