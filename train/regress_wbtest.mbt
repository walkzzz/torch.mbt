///|
/// A model that predicts the same number for every row: every weight zero, the
/// single bias set to `value`. The residual is then `value - target`, which makes
/// mse / mae / r2 hand-checkable instead of depending on an initialisation.
fn constant_model(value : Double) -> @nn.Linear raise {
  let layer = @nn.Linear::new(2, 1, seed=940)
  let m : &@nn.Module = layer
  let params = m.parameters()
  // parameters() is [weight, bias]; zero the weights first, then pin the bias.
  for p in params {
    for j in 0..<p.numel() {
      p.data[j] = 0.0
    }
  }
  params[1].data[0] = value
  layer
}

///|
/// Three rows with targets 1, 2, 3: mean 2 and total sum of squares 2, so the
/// arithmetic below can be done by hand.
fn three_rows() -> (@tensor.Tensor, @tensor.Tensor) raise {
  let inputs = @tensor.Tensor::from_data([0.0, 0.0, 0.1, 0.1, 0.2, 0.2], [3, 2])
  let targets = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3, 1])
  (inputs, targets)
}

///|
/// A model predicting 0 against targets 1, 2, 3: mse 14/3, mae 2, and r2 well below
/// zero because the mean alone would have been closer than a flat 0.
test "regression scores are computed by hand" {
  let (inputs, targets) = three_rows()
  let model = constant_model(0.0)
  let m : &@nn.Module = model
  let report = evaluate_regression(m, inputs, targets, batch_size=3)
  assert_eq(report.samples(), 3)
  assert_eq(report.elements(), 3)
  assert_true(report.mse() == 14.0 / 3.0)
  assert_true(report.mae() == 2.0)
  assert_true(report.rmse() == report.mse().sqrt())
  assert_true(report.r2_defined())
  assert_true(report.r2() == 1.0 - 14.0 / 2.0)
}

///|
/// Constant targets have no variance to explain. The ratio would be 0/0, so r2
/// reports 0 and says it is undefined -- while mse and mae still describe the miss.
test "constant targets leave r2 undefined but the errors measured" {
  let inputs = @tensor.Tensor::from_data([0.0, 0.0, 0.1, 0.1], [2, 2])
  let targets = @tensor.Tensor::from_data([4.0, 4.0], [2, 1])
  let model = constant_model(2.0)
  let m : &@nn.Module = model
  let report = evaluate_regression(m, inputs, targets, batch_size=2)
  assert_true(!report.r2_defined())
  assert_true(report.r2() == 0.0)
  assert_true(report.mse() == 4.0)
  assert_true(report.mae() == 2.0)
}

///|
/// A linear regression trains to the line it was generated from: the loss falls,
/// r2 goes to nearly 1, and the recorded history is one row per epoch with no
/// metric column filled in.
test "a straight line fits in one call" {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<64 {
    let x = i.to_double() / 16.0 - 2.0
    xs.push(x)
    xs.push(0.0)
    ys.push(2.0 * x - 1.0)
  }
  let inputs = @tensor.Tensor::from_data(xs, [64, 2])
  let targets = @tensor.Tensor::from_data(ys, [64, 1])
  let layer = @nn.Linear::new(2, 1, seed=941)
  let m : &@nn.Module = layer
  let before = evaluate_regression(m, inputs, targets)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let history = fit_regression(
    m,
    optimizer,
    inputs,
    targets,
    epochs=60,
    batch_size=16,
    seed=7,
  )
  let after = evaluate_regression(m, inputs, targets)
  assert_eq(history.length(), 60)
  assert_true(after.mse() < before.mse())
  assert_true(after.mse() < 0.02)
  assert_true(after.r2() > 0.98)
  assert_true(after.r2_defined())
  // Accuracy has no meaning for a real-valued target, so the metric column stays
  // empty rather than borrowing a number from the classifier side.
  assert_eq(history.metric_at(0), None)
  assert_true(history.loss_at(59) < history.loss_at(0))
}

///|
/// A `[N, 1]` prediction against a `[N, 2]` target is refused instead of being
/// broadcast: silently scoring one output twice would report a number that belongs
/// to no model.
test "a shape mismatch is refused, not broadcast" {
  let inputs = @tensor.Tensor::from_data([0.0, 0.0, 0.1, 0.1], [2, 2])
  let targets = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let layer = @nn.Linear::new(2, 1, seed=942)
  let m : &@nn.Module = layer
  let mut measured = false
  ignore(evaluate_regression(m, inputs, targets, batch_size=2)) catch {
    _ => measured = true
  }
  assert_true(measured)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let mut trained = false
  ignore(fit_regression(m, optimizer, inputs, targets, epochs=2, batch_size=2)) catch {
    _ => trained = true
  }
  assert_true(trained)
}

///|
/// A learning-rate schedule reaches the regression driver the same way it reaches
/// `fit`: the rate after the run is the one the plan asked for at the last epoch.
test "the regression driver replays a schedule" {
  let (inputs, targets) = three_rows()
  let layer = @nn.Linear::new(2, 1, seed=943)
  let m : &@nn.Module = layer
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let plan = @optim.StepLR::new(0.5, step_size=2, gamma=0.5)
  let schedule : &@optim.LrSchedule = plan
  let history = fit_regression(
    m,
    optimizer,
    inputs,
    targets,
    epochs=5,
    batch_size=3,
    schedule~,
  )
  assert_eq(history.length(), 5)
  assert_true(optimizer.learning_rate() == plan.lr(4))
  assert_true(optimizer.learning_rate() < 0.5)
}
