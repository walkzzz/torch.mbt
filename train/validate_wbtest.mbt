///|
fn val_dataset(
  samples : Int32,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 7).to_double() / 8.0 - 0.375
    let b = (i % 5).to_double() / 9.0 - 0.222
    xs.push(a)
    xs.push(b)
    let mut label = if a + b > 0.0 { 1.0 } else { 0.0 }
    if i % 11 == 0 {
      label = 1.0 - label
    }
    ys.push(label)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
fn val_model(seed : Int32) -> @nn.Sequential raise @core.TorchError {
  @nn.Sequential::new([
    @nn.Linear::new(2, 16, seed~),
    @nn.ReLU::new(),
    @nn.Linear::new(16, 2, seed=seed + 1),
  ])
}

///|
/// The run records one validation loss per epoch, keeps the best one, and both
/// sides score the model that the validation loss chose.
test "validation picks the epoch it liked best" {
  let (inputs, targets) = val_dataset(96)
  let model = val_model(770)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let report = fit_validated(
    m,
    optimizer,
    inputs,
    targets,
    epochs=40,
    every=4,
    patience=50,
    batch_size=8,
    seed=1,
  )
  assert_eq(report.epochs_run(), 40)
  assert_true(!report.stopped())
  assert_eq(report.val_losses(), 40)
  // The kept epoch is the minimum of the validation curve, not the last row.
  let mut lowest = report.val_loss_at(0)
  for i in 1..<report.val_losses() {
    if report.val_loss_at(i) < lowest {
      lowest = report.val_loss_at(i)
    }
  }
  assert_true(report.best_val_loss() == lowest)
  assert_true(report.restored())
  assert_true(report.train_accuracy() >= 0.8)
  assert_true(report.val_accuracy() >= 0.7)
}

///|
/// A validation curve that cannot improve stops the run, and only the epochs that
/// were actually measured are recorded.
test "an unreachable improvement stalls on the validation curve" {
  let (inputs, targets) = val_dataset(48)
  let model = val_model(771)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let report = fit_validated(
    m,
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
  assert_eq(report.history().length(), 3)
}

///|
/// The split must be usable: no training rows or no validation rows is refused
/// before a single parameter moves.
test "split arguments are validated" {
  let (inputs, targets) = val_dataset(8)
  let model = val_model(772)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let mut raised = false
  ignore(fit_validated(m, optimizer, inputs, targets, epochs=4, every=1)) catch {
    _ => raised = true
  }
  assert_true(raised)
  // Row 0 is always the first validation row, so an empty validation split cannot
  // be built from `every`; a target/label mismatch is the other way in.
  let short = @tensor.Tensor::from_data([0.0], [1], dtype=@core.DType::I32)
  let mut raised2 = false
  ignore(fit_validated(m, optimizer, inputs, short, epochs=4, every=4)) catch {
    _ => raised2 = true
  }
  assert_true(raised2)
  let empty = fit_validated(m, optimizer, inputs, targets, epochs=0, every=4)
  assert_eq(empty.epochs_run(), 0)
  assert_eq(empty.val_losses(), 0)
  assert_true(!empty.restored())
  let mut raised3 = false
  ignore(empty.val_loss_at(0)) catch {
    _ => raised3 = true
  }
  assert_true(raised3)
}

///|
/// The exported table has one header plus one row per measured epoch, and every
/// row carries both losses in the columns its header names.
test "the two-column report exports cleanly" {
  let (inputs, targets) = val_dataset(48)
  let model = val_model(773)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let report = fit_validated(
    m,
    optimizer,
    inputs,
    targets,
    epochs=6,
    every=4,
    patience=50,
    batch_size=8,
    seed=2,
  )
  let lines = report.to_csv().split("\n").collect()
  assert_eq(lines.length(), 7)
  assert_true(lines[0] == "epoch,train_loss,val_loss,train_accuracy")
  let fields = lines[5].split(",").collect()
  assert_eq(fields.length(), 4)
  // The header occupies line 0, so line 5 is epoch 4.
  assert_true(fields[0].to_owned() == "4")
  assert_true(fields[1].to_owned() == report.history().loss_at(4).to_string())
  assert_true(fields[2].to_owned() == report.val_loss_at(4).to_string())
  assert_true(fields[3].to_owned() != "")
}

///|
/// The validation driver advances the schedule in step with the epochs it runs.
test "a validated run reads the schedule by epoch" {
  let (inputs, targets) = val_dataset(48)
  let model = val_model(774)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let o : &@optim.Optimizer = optimizer
  let plan = @optim.StepLR::new(0.5, step_size=2, gamma=0.5)
  let report = fit_validated(
    m,
    o,
    inputs,
    targets,
    epochs=5,
    every=4,
    patience=50,
    batch_size=8,
    schedule=(plan : &@optim.LrSchedule),
  )
  assert_eq(report.epochs_run(), 5)
  assert_true(o.learning_rate() == plan.lr(4))
  assert_true(o.learning_rate() < 0.5)
}
