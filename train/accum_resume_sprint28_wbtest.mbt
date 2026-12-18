///|
/// S28: resuming a sliced run, and the two conversions around it.
///
/// `fit_accum` reads the learning-rate schedule and the row number from the
/// curve it is appending to, not from a counter it keeps itself. That is what
/// makes a run resumable: hand it a curve of two rows and it writes epoch 2,
/// asking the schedule for its third rate. Nothing in the signature says so --
/// `history?` and `schedule?` are both optional -- and a driver that reset the
/// counter would draw a curve that looks fine until someone compares it with
/// the unsliced run.
///
/// The same file pins the reporting seam: `to_epoch_report` exists so that a
/// caller can put the sliced and unsliced drivers behind one reporting path, so
/// every field has to survive the conversion, and an empty epoch has to report
/// zeros rather than dividing by zero.

///|
/// A schedule the driver can be pointed at: `StepLR` halves the rate every
/// epoch, so the rate the optimizer holds after a run names the last index the
/// driver asked for (`0.1`, `0.05`, `0.025` for indices 0, 1, 2).
fn sprint28_schedule() -> @optim.StepLR raise @core.TorchError {
  @optim.StepLR::new(0.1, step_size=1, gamma=0.5)
}

///|
test "a resumed sliced run numbers its rows from the curve it was given" {
  let (inputs, targets) = accum_dataset()
  let model : &@nn.Module = accum_model(5280)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.2)
  let first = fit_accum(
    model,
    optimizer,
    inputs,
    targets,
    epochs=1,
    batch_size=10,
    micro_batch=4,
    seed=7,
  )
  assert_eq(first.length(), 1)
  // Resume: two more epochs on top of the one just drawn.
  let second = fit_accum(
    model,
    optimizer,
    inputs,
    targets,
    epochs=2,
    batch_size=10,
    micro_batch=4,
    seed=7,
    history=first,
  )
  assert_eq(second.length(), 3)
  // The row numbers continue rather than restart, so a plot of the curve has no
  // repeated epoch and early stopping reads the right index.
  assert_eq(second.epoch_at(0), 0)
  assert_eq(second.epoch_at(1), 1)
  assert_eq(second.epoch_at(2), 2)
}

///|
test "a resumed run asks the schedule for the rate of the next epoch" {
  let (inputs, targets) = accum_dataset()
  let model : &@nn.Module = accum_model(5281)
  let sgd = @optim.SGD::new(model.parameters(), 0.2)
  let optimizer : &@optim.Optimizer = sgd
  let schedule = sprint28_schedule()
  let plan : &@optim.LrSchedule = schedule
  let curve = fit_accum(
    model,
    optimizer,
    inputs,
    targets,
    epochs=2,
    batch_size=10,
    micro_batch=5,
    schedule=plan,
  )
  assert_eq(curve.length(), 2)
  // Two epochs consumed indices 0 and 1, so the optimizer holds the rate the
  // schedule gives index 1: 0.1 halved once.
  assert_true((sgd.learning_rate() - 0.05).abs() < 1.0e-12)
  let resumed = fit_accum(
    model,
    optimizer,
    inputs,
    targets,
    epochs=1,
    batch_size=10,
    micro_batch=5,
    history=curve,
    schedule=plan,
  )
  assert_eq(resumed.length(), 3)
  // Index 2 -> 0.025: the schedule follows the curve, not a per-call counter.
  // A driver that reset its epoch counter would hand out 0.1 here instead.
  assert_true((sgd.learning_rate() - 0.025).abs() < 1.0e-12)
}

///|
test "the accumulated report survives the conversion to an epoch report" {
  let (inputs, targets) = accum_dataset()
  let model : &@nn.Module = accum_model(5282)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.2)
  let report = train_epoch_accum(
    model,
    optimizer,
    inputs,
    targets,
    batch_size=4,
    micro_batch=3,
    epoch=6,
  )
  let plain = report.to_epoch_report()
  // Six fields, all explicit: the conversion must not silently drop the ones the
  // unsliced report has no slot for.
  assert_eq(plain.loss, report.loss())
  assert_eq(plain.accuracy, report.accuracy())
  assert_eq(plain.batches, report.batches())
  assert_eq(plain.samples, report.samples())
  assert_eq(plain.epoch, report.epoch())
  assert_eq(plain.grad_norm, report.grad_norm())
  // Ten samples in batches of four: 3 steps, and the four slices are 3+1, 3+1, 2.
  assert_eq(report.batches(), 3)
  assert_eq(report.samples(), 10)
  assert_eq(report.slices(), 5)
  assert_eq(report.epoch(), 6)
}

///|
test "an epoch with no samples reports zeros instead of dividing by zero" {
  let empty_x = @tensor.Tensor::from_data([], [0, 2])
  let empty_y = @tensor.Tensor::from_data([], [0], dtype=@core.DType::I32)
  let model : &@nn.Module = accum_model(5283)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.2)
  let report = train_epoch_accum(
    model,
    optimizer,
    empty_x,
    empty_y,
    batch_size=4,
    micro_batch=2,
    epoch=1,
  )
  assert_eq(report.loss(), 0.0)
  assert_eq(report.accuracy(), 0.0)
  assert_eq(report.grad_norm(), 0.0)
  assert_eq(report.batches(), 0)
  assert_eq(report.slices(), 0)
  assert_eq(report.samples(), 0)
  // The regression twin has the same guard, so a caller can rely on it either way.
  let mse = train_epoch_mse_accum(
    model,
    optimizer,
    @tensor.Tensor::from_data([], [0, 2]),
    @tensor.Tensor::from_data([], [0, 2]),
    batch_size=4,
    micro_batch=2,
  )
  assert_eq(mse.loss(), 0.0)
  assert_eq(mse.grad_norm(), 0.0)
  assert_eq(mse.epoch(), 0)
}

///|
test "the slice-count column says where the ragged tail was consumed" {
  let (inputs, targets) = accum_dataset()
  let model : &@nn.Module = accum_model(5284)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.2)
  // Batch 10 in slices of 4 is three slices per batch, not the four a naive
  // "slices = batch_size / micro_batch" would claim.
  let split = train_epoch_accum(
    model,
    optimizer,
    inputs,
    targets,
    batch_size=10,
    micro_batch=4,
  )
  assert_eq(split.slices(), 3)
  assert_eq(split.to_epoch_report().batches, 1)
  // A batch that divides evenly reports the requested factor instead.
  let even = train_epoch_accum(
    model,
    optimizer,
    inputs,
    targets,
    batch_size=10,
    micro_batch=5,
  )
  assert_eq(even.slices(), 2)
  // And the regression driver counts the same way.
  let (rx, ry) = accum_regression_data()
  let regression = train_epoch_mse_accum(
    model,
    optimizer,
    rx,
    ry,
    batch_size=10,
    micro_batch=4,
  )
  assert_eq(regression.slices(), 3)
  assert_eq(regression.to_regression_epoch().samples, 10)
}

///|
test "a negative epoch count is refused by both sliced drivers" {
  let (inputs, targets) = accum_dataset()
  let model : &@nn.Module = accum_model(5285)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.2)
  let err = try {
    ignore(fit_accum(model, optimizer, inputs, targets, epochs=-1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    err, "InvalidArgument: fit_accum epochs must be non-negative, got -1",
  )
  let (rx, ry) = accum_regression_data()
  let err_regression = try {
    ignore(fit_regression_accum(model, optimizer, rx, ry, epochs=-2))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    err_regression, "InvalidArgument: fit_regression_accum epochs must be non-negative, got -2",
  )
}
