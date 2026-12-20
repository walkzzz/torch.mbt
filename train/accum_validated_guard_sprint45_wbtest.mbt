///|
/// S45: the guards and optional branches of the sliced validated driver.
///
/// `fit_validated_accum` is a thin wrapper over the same held-out split,
/// early-stop and best-weights logic as `fit_validated`; only the training epoch
/// is sliced. What belongs to the wrapper alone is checked here:
///
///   the five guards that can refuse a call before any epoch runs, each with
///   its exact message: flat input, `every <= 1`, negative epochs, a target
///   count that disagrees with the rows, and a split that leaves no training
///   rows.
///
///   the two optional branches: a schedule is read at the curve's epoch index,
///   and a call without `seed` runs the unseeded epoch path (the seeded path is
///   already covered by the reduction test).
///
///   `restore_best=false` leaves the last epoch's weights in place even when a
///   best snapshot exists, and says `restored=false` in the report.

///|
test "validated accumulation refuses flat input, every=1 and negative epochs" {
  let (inputs, targets) = accum_val_data()
  let model = accum_val_model(6401)
  let twin = accum_val_model(6401)
  let m : &@nn.Module = model
  let other : &@nn.Module = twin
  let optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let opt : &@optim.Optimizer = optimizer
  let before = opt.learning_rate()
  let flat = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let flat_y = @tensor.Tensor::from_data(
    [0.0, 1.0],
    [2],
    dtype=@core.DType::I32,
  )
  let rank = try {
    ignore(
      fit_validated_accum(
        m,
        opt,
        flat,
        flat_y,
        epochs=1,
        every=4,
        batch_size=2,
        micro_batch=1,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rank, "InvalidArgument: fit_validated_accum expects an [N, ...] input, got rank 1",
  )
  let every = try {
    ignore(
      fit_validated_accum(
        m,
        opt,
        inputs,
        targets,
        epochs=1,
        every=1,
        batch_size=4,
        micro_batch=2,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    every, "InvalidArgument: fit_validated_accum needs every > 1 to leave a training split, got 1",
  )
  let epochs = try {
    ignore(
      fit_validated_accum(
        m,
        opt,
        inputs,
        targets,
        epochs=-1,
        every=4,
        batch_size=4,
        micro_batch=2,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    epochs, "InvalidArgument: fit_validated_accum epochs must be non-negative, got -1",
  )
  // None of the three refusals reached the first update.
  assert_eq(opt.learning_rate(), before)
  assert_eq(accum_param_gap(m.parameters(), other.parameters()), 0.0)
}

///|
test "validated accumulation refuses a target mismatch and an empty train split" {
  let (inputs, _) = accum_val_data()
  let model = accum_val_model(6402)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let opt : &@optim.Optimizer = optimizer
  let short = @tensor.Tensor::from_data(
    [0.0, 0.0, 1.0],
    [3],
    dtype=@core.DType::I32,
  )
  let rows = try {
    ignore(
      fit_validated_accum(
        m,
        opt,
        inputs,
        short,
        epochs=1,
        every=4,
        batch_size=4,
        micro_batch=2,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rows, "ShapeMismatch: fit_validated_accum needs one target per row: 3 vs 20",
  )
  // One row with every=2: index 0 is always validation, so the training half
  // of the split is empty.
  let tiny_x = @tensor.Tensor::from_data([0.1, 0.2], [1, 2])
  let tiny_y = @tensor.Tensor::from_data([0.0], [1], dtype=@core.DType::I32)
  let split = try {
    ignore(
      fit_validated_accum(
        m,
        opt,
        tiny_x,
        tiny_y,
        epochs=1,
        every=2,
        batch_size=1,
        micro_batch=1,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    split, "InvalidArgument: fit_validated_accum split left 0 training and 1 validation rows",
  )
}

///|
test "validated accumulation applies the schedule and runs without a seed" {
  let (inputs, targets) = accum_val_data()
  let model = accum_val_model(6403)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let opt : &@optim.Optimizer = optimizer
  let plan = @optim.ExponentialLR::new(0.5, gamma=0.9)
  // No `seed~`: exercises the unseeded epoch branch. The schedule is read at
  // the curve index for each epoch (0 then 1), leaving the rate for index 1.
  let report = fit_validated_accum(
    m,
    opt,
    inputs,
    targets,
    epochs=2,
    every=4,
    patience=3,
    batch_size=5,
    micro_batch=3,
    schedule=(plan : &@optim.LrSchedule),
  )
  assert_eq(report.epochs_run(), 2)
  assert_eq(report.history().length(), 2)
  assert_eq(report.val_losses(), 2)
  assert_true(opt.learning_rate() == (plan : &@optim.LrSchedule).rate_at(1))
}

///|
test "validated accumulation leaves the last weights when restore_best is false" {
  let (inputs, targets) = accum_val_data()
  let model = accum_val_model(6404)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let opt : &@optim.Optimizer = optimizer
  let report = fit_validated_accum(
    m,
    opt,
    inputs,
    targets,
    epochs=10,
    every=4,
    patience=2,
    min_delta=1.0e9,
    batch_size=15,
    micro_batch=4,
    seed=8,
    restore_best=false,
  )
  assert_true(report.stopped())
  assert_eq(report.epochs_run(), 3)
  assert_true(!report.restored())
  // A best snapshot was recorded, but the driver did not apply it.
  assert_true(report.best_epoch() < report.epochs_run())
}
