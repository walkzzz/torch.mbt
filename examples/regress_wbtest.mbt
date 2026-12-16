///|
/// A two-output linear map is recoverable exactly from noiseless data, so the run is
/// a check on the driver rather than on the optimiser's luck: the held-out error has
/// to fall from its starting point to essentially nothing, on both columns at once.
test "a two-output regression reaches the map it was generated from" {
  let run = train_linear_regression(samples=128, epochs=200)
  assert_eq(run.samples(), 128)
  assert_eq(run.features(), 2)
  assert_eq(run.outputs(), 2)
  assert_true(run.epochs() > 0)
  assert_true(run.best_epoch() < run.epochs())
  // Before training the map is wrong enough to score worse than the mean would.
  assert_true(run.mse_before() > 0.1)
  assert_true(run.mse_before() > run.val_mse())
  assert_true(run.val_mse() < 1.0e-6)
  assert_true(run.train_mse() < 1.0e-6)
  assert_true(run.val_r2() > 0.999999)
}

///|
/// The row count is the only argument the example refuses to take a bad value for: a
/// split needs both sides, and a handful of rows makes the validation set empty.
test "too few rows are refused" {
  let mut refused = false
  ignore(train_linear_regression(samples=4)) catch {
    _ => refused = true
  }
  assert_true(refused)
}
