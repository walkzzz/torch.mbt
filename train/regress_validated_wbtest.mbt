///|
/// A noiseless line: `y = 3x + 1` on 48 rows with one feature, so a linear model can
/// fit it exactly and the validation curve should fall the whole way.
fn line_data(samples : Int32) -> (@tensor.Tensor, @tensor.Tensor) raise {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let x = i.to_double() / 8.0 - 3.0
    xs.push(x)
    ys.push(3.0 * x + 1.0)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 1])
  let targets = @tensor.Tensor::from_data(ys, [samples, 1])
  (inputs, targets)
}

///|
/// The validation curve is measured every epoch, both curves have one row per epoch,
/// and the restored snapshot leaves the model scoring what the report claims.
test "a validated regression run records both curves" {
  let (inputs, targets) = line_data(48)
  let model : &@nn.Module = @nn.Linear::new(1, 1, seed=990)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  let report = fit_regression_validated(
    model,
    optimizer,
    inputs,
    targets,
    epochs=40,
    every=4,
    patience=40,
    batch_size=8,
    seed=2,
  )
  assert_eq(report.epochs_run(), 40)
  assert_eq(report.val_losses(), 40)
  assert_eq(report.history().length(), 40)
  assert_true(!report.stopped())
  assert_true(report.restored())
  assert_true(report.val_mse_at(39) < report.val_mse_at(0))
  // The best epoch is the row the keeper kept, and the closing measurement agrees
  // with that row rather than with the last one -- the run went on after it.
  assert_true(report.best_epoch() < report.epochs_run())
  assert_true(report.val_mse() == report.best_val_mse())
  assert_true(report.val_mse() < 1.0e-6)
  assert_true(report.val_r2_defined())
  assert_true(report.val_r2() > 0.999)
}

///|
/// An impossible `min_delta` makes every epoch a bad one, so the stopping rule has to
/// fire on its own: patience 2 means three consecutive bad epochs end the run.
test "stopping fires when the validation error never improves" {
  let (inputs, targets) = line_data(48)
  let model : &@nn.Module = @nn.Linear::new(1, 1, seed=991)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  let report = fit_regression_validated(
    model,
    optimizer,
    inputs,
    targets,
    epochs=30,
    every=4,
    patience=2,
    min_delta=1.0e9,
    batch_size=8,
  )
  assert_true(report.stopped())
  assert_eq(report.epochs_run(), 3)
  assert_eq(report.val_losses(), 3)
  // The run really trained -- the curve moved -- and stopped anyway, because no
  // drop could clear the delta the caller asked for.
  assert_true(report.val_mse_at(2) < report.val_mse_at(0))
}

///|
/// The two-column export has one header and one row per measured epoch, and the
/// columns are the two losses -- there is no accuracy column to fill in.
test "the regression validation table exports two columns" {
  let (inputs, targets) = line_data(16)
  let model : &@nn.Module = @nn.Linear::new(1, 1, seed=992)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  let report = fit_regression_validated(
    model,
    optimizer,
    inputs,
    targets,
    epochs=3,
    every=4,
    patience=10,
    batch_size=4,
  )
  let lines = report.to_csv().split("\n").collect()
  assert_eq(lines.length(), 4)
  assert_eq(lines[0].to_owned(), "epoch,train_mse,val_mse")
  assert_eq(lines[1].split(",").collect().length(), 3)
  let mut out_of_range = false
  ignore(report.val_mse_at(3)) catch {
    _ => out_of_range = true
  }
  assert_true(out_of_range)
}

///|
/// A split that leaves one side empty is refused, and so is a target row count that
/// disagrees with the input -- the same two mistakes `fit_validated` refuses.
test "the regression validation driver refuses bad splits" {
  let (inputs, targets) = line_data(8)
  let model : &@nn.Module = @nn.Linear::new(1, 1, seed=993)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  let mut bad_every = false
  ignore(
    fit_regression_validated(
      model,
      optimizer,
      inputs,
      targets,
      epochs=2,
      every=1,
    ),
  ) catch {
    _ => bad_every = true
  }
  assert_true(bad_every)
  let short = @tensor.Tensor::from_data([0.0], [1, 1])
  let mut bad_target = false
  ignore(
    fit_regression_validated(model, optimizer, inputs, short, epochs=2, every=2),
  ) catch {
    _ => bad_target = true
  }
  assert_true(bad_target)
}
