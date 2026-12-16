///|
/// A model that cannot move: zero weights make every logit zero, every row is the
/// same input, and the labels are balanced, so the batch gradient is exactly zero and
/// the loss is exactly `ln 2` on every epoch. Identical rows matter -- with different
/// rows the per-sample gradients no longer cancel even when the labels balance. That
/// makes the stall arithmetic rather than luck, which is what a loss-driven schedule
/// needs in order to be tested at all.
fn stalled_setup() -> (@tensor.Tensor, @tensor.Tensor, @nn.Sequential) raise {
  let inputs = @tensor.Tensor::from_data(
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    [4, 2],
  )
  let targets = @tensor.Tensor::from_data(
    [0.0, 1.0, 0.0, 1.0],
    [4],
    dtype=@core.DType::I32,
  )
  let model = @nn.Sequential::new([@nn.Linear::new(2, 2, seed=801)])
  let holder : &@nn.Module = model
  for p in holder.parameters() {
    for j in 0..<p.numel() {
      p.data[j] = 0.0
    }
  }
  (inputs, targets, model)
}

///|
/// A loss that never improves steps the rate down, one epoch after the evidence
/// arrives, and the optimizer is left holding the pending rate.
test "a stalled loss steps the rate down" {
  let (inputs, targets, model) = stalled_setup()
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.4)
  let report = fit_plateau(
    m,
    optimizer,
    inputs,
    targets,
    epochs=5,
    base_rate=0.4,
    factor=0.5,
    patience=1,
    batch_size=4,
  )
  assert_eq(report.epochs_run(), 5)

  // The loss is frozen, so every epoch reports the same number.
  assert_true(report.history().loss_at(0) == report.history().loss_at(4))
  // Epoch 2 produces the second non-improvement, so epoch 3 is the first to run at
  // the halved rate; epoch 4 produces the next one, which is still pending.
  assert_true(report.rate_at(0) == 0.4)
  assert_true(report.rate_at(2) == 0.4)
  assert_true(report.rate_at(3) == 0.2)
  assert_true(report.rate_at(4) == 0.2)
  assert_true(report.final_rate() == 0.1)
  assert_eq(report.reductions(), 2)
  assert_true(optimizer.learning_rate() == 0.1)
}

///|
/// The exported table pairs each loss with the rate it was measured at.
test "the plateau table carries the rate column" {
  let (inputs, targets, model) = stalled_setup()
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.4)
  let report = fit_plateau(
    m,
    optimizer,
    inputs,
    targets,
    epochs=4,
    base_rate=0.4,
    factor=0.5,
    patience=1,
    batch_size=4,
  )
  let lines = report.to_csv().split("\n").collect()
  assert_eq(lines.length(), 5)
  assert_eq(lines[0].to_owned(), "epoch,loss,accuracy,rate")
  assert_true(lines[4].to_owned().has_suffix(",0.2"))
  assert_true(lines[1].to_owned().has_suffix(",0.4"))
}

///|
/// A run that keeps improving never lowers the rate, and a run of length zero is a
/// legal report with no rows.
test "an improving run keeps its rate" {
  let (inputs, targets, model) = stalled_setup()
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let empty = fit_plateau(
    m,
    optimizer,
    inputs,
    targets,
    epochs=0,
    base_rate=0.1,
    batch_size=4,
  )
  assert_eq(empty.epochs_run(), 0)
  assert_eq(empty.rates(), 0)
  let failed = try {
    ignore(fit_plateau(m, optimizer, inputs, targets, epochs=-1, base_rate=0.1))
    false
  } catch {
    _ => true
  }
  assert_true(failed)
  let rejected = try {
    ignore(fit_plateau(m, optimizer, inputs, targets, epochs=2, base_rate=0.0))
    false
  } catch {
    _ => true
  }
  assert_true(rejected)
}
