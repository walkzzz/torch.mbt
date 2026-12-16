///|
fn early_dataset(
  samples : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 5).to_double() / 6.0 - 0.4
    let b = (i % 3).to_double() / 7.0 - 0.2
    xs.push(a)
    xs.push(b)
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
fn early_model(seed : Int32) -> @nn.Sequential raise @core.TorchError {
  @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed~),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=seed + 1),
  ])
}

///|
/// An improvement threshold nothing can reach, so the stopper must fire after exactly
/// `patience` unproductive epochs and the curve must record only those.
test "a stalled run stops after patience epochs" {
  let (inputs, targets) = early_dataset(12)
  let model = early_model(720)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let report = fit_early(
    m,
    optimizer,
    inputs,
    targets,
    epochs=20,
    patience=3,
    min_delta=1.0e9,
    batch_size=4,
  )
  assert_true(report.stopped())
  assert_eq(report.epochs_run(), 4)
  assert_eq(report.history().length(), 4)
  // The stopper is deaf to improvements by design, but the snapshot keeper is
  // not: epoch 3 still holds the lowest loss, and that is what gets restored.
  assert_eq(report.best_epoch(), 3)
  assert_true(report.restored())
  assert_true(report.best_loss() == report.history().loss_at(3))
  assert_true(report.best_loss() < report.history().loss_at(0))
}

///|
/// When the budget runs out before the stopper does, the run is simply complete:
/// every epoch is recorded, nothing is rolled back if the last epoch was best.
test "a full run reports every epoch" {
  let (inputs, targets) = early_dataset(16)
  let model = early_model(721)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let report = fit_early(
    m,
    optimizer,
    inputs,
    targets,
    epochs=12,
    patience=50,
    batch_size=4,
    seed=2,
  )
  assert_true(!report.stopped())
  assert_eq(report.epochs_run(), 12)
  assert_eq(report.history().length(), 12)
  assert_true(report.best_loss() <= report.history().loss_at(11))
}

///|
/// `restore_best=false` keeps the final weights and says so.
test "rollback can be declined" {
  let (inputs, targets) = early_dataset(12)
  let model = early_model(722)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let report = fit_early(
    m,
    optimizer,
    inputs,
    targets,
    epochs=20,
    patience=2,
    min_delta=1.0e9,
    batch_size=4,
    restore_best=false,
  )
  assert_true(report.stopped())
  assert_true(!report.restored())
}

///|
/// Zero epochs is an empty run; an invalid patience is refused.
test "budget arguments are validated" {
  let (inputs, targets) = early_dataset(8)
  let model = early_model(723)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let empty = fit_early(m, optimizer, inputs, targets, epochs=0, batch_size=4)
  assert_eq(empty.epochs_run(), 0)
  assert_true(empty.history().is_empty())
  assert_true(!empty.restored())
  let mut raised = false
  ignore(
    fit_early(m, optimizer, inputs, targets, epochs=3, patience=0, batch_size=4),
  ) catch {
    _ => raised = true
  }
  assert_true(raised)
}

///|
/// The budget driver advances the schedule only for epochs it actually runs: an
/// early stop leaves the rate of the last epoch, not the one it would have run.
test "an early stop leaves the rate of the last epoch run" {
  let (inputs, targets) = early_dataset(12)
  let model = early_model(724)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let o : &@optim.Optimizer = optimizer
  let plan = @optim.ExponentialLR::new(0.5, gamma=0.9)
  let report = fit_early(
    m,
    o,
    inputs,
    targets,
    epochs=30,
    patience=2,
    min_delta=1.0e9,
    batch_size=4,
    schedule=(plan : &@optim.LrSchedule),
  )
  assert_true(report.stopped())
  assert_eq(report.epochs_run(), 3)
  assert_true(o.learning_rate() == plan.lr(2))
}
