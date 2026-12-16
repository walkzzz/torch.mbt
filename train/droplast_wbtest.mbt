///|
/// `drop_last` now reaches `fit_validated`'s epoch loop as well. With a batch size
/// that does not divide the row count, dropping the remainder has to still leave a
/// usable run: the report is based on the batches actually visited, not on a count
/// that assumed every row was seen.
test "fit_validated forwards drop_last without losing the run" {
  let samples : Int32 = 47
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 7).to_double() / 8.0 - 0.375
    let b = (i % 5).to_double() / 9.0 - 0.222
    xs.push(a)
    xs.push(b)
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed=970),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=971),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.3)
  let report = fit_validated(
    model,
    optimizer,
    inputs,
    targets,
    epochs=6,
    every=4,
    batch_size=5,
    drop_last=true,
  )
  assert_eq(report.epochs_run(), 6)
  assert_eq(report.val_losses(), 6)
  // Finite numbers, not a NaN from dividing by a batch count that included the
  // dropped remainder.
  let last = report.best_val_loss()
  assert_true(last - last == 0.0)
  assert_true(report.val_loss_at(5) - report.val_loss_at(5) == 0.0)
}
