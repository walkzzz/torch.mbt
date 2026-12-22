///|
/// S55: the guards and the empty columns of the early-stop, plateau and
/// validation-driven drivers.
///
/// Every driver in `train/` shares the same opening: reject what cannot be
/// trained (a negative epoch count, a rank-1 input, a split that leaves one side
/// empty), then carry the curve it was handed. The shared shape is exactly why
/// each driver still needs its own case: the guard fires before the first step,
/// so a driver that misplaced it would move the model and *then* refuse, and a
/// caller retrying with a corrected argument would be training from a different
/// starting point.
///
/// The two CSV cases are the other half. A curve that came from a regression run
/// carries losses but no metric, and the classification drivers render that as an
/// empty column rather than `0.0` -- a missing accuracy and a measured zero are
/// different facts, and a CSV that conflates them is unreadable.

///|
test "fit_early refuses a negative epoch count before the first step" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(61)
  let net : &@nn.Module = model
  let optimizer = @optim.SGD::new(net.parameters(), 0.1)
  let opt : &@optim.Optimizer = optimizer
  let before = opt.learning_rate()
  let refused = try {
    ignore(fit_early(net, opt, inputs, targets, epochs=-1, batch_size=5))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    refused, "InvalidArgument: fit_early epochs must be non-negative, got -1",
  )
  // Nothing moved: the refusal is a refusal, not a partial run.
  assert_eq(opt.learning_rate(), before)
  // A carried curve is appended to, and the carried entry survives untouched.
  let prior = History::new()
  ignore(prior.append(loss=1.25, metric=0.5))
  let report = fit_early(
    net,
    opt,
    inputs,
    targets,
    epochs=1,
    batch_size=5,
    history=prior,
  )
  assert_eq(report.history().length(), 2)
  assert_eq(report.history().loss_at(0), 1.25)
  assert_eq(report.history().metric_at(0).unwrap(), 0.5)
}

///|
test "fit_plateau forwards its seed, bounds rate_at, and leaves a missing metric blank" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(62)
  let net : &@nn.Module = model
  let optimizer = @optim.SGD::new(net.parameters(), 0.2)
  let opt : &@optim.Optimizer = optimizer
  let report = fit_plateau(
    net,
    opt,
    inputs,
    targets,
    epochs=2,
    base_rate=0.2,
    batch_size=5,
    seed=62,
  )
  assert_eq(report.rate_at(0), 0.2)
  assert_eq(report.epochs_run(), 2)
  let out_of_range = try {
    ignore(report.rate_at(2))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    out_of_range, "InvalidArgument: rate row 2 is out of range for 2 epochs",
  )
  // A curve with losses but no metric renders an empty accuracy column: the
  // drivers that produce accuracy always fill it, but a carried regression curve
  // does not have one, and "absent" must not print as `0.0`.
  let bare = History::new()
  ignore(bare.append(loss=0.5))
  let synthetic : PlateauFitReport = {
    history: bare,
    rates: [0.1],
    epochs_run: 1,
    reductions: 0,
    final_rate: 0.1,
    best_loss: 0.5,
  }
  assert_eq(synthetic.to_csv(), "epoch,loss,accuracy,rate\n0,0.5,,0.1")
}

///|
test "fit_validated refuses a rank-1 input, a negative epoch count and an empty split" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(63)
  let net : &@nn.Module = model
  let optimizer = @optim.SGD::new(net.parameters(), 0.1)
  let opt : &@optim.Optimizer = optimizer
  let rank = try {
    ignore(
      fit_validated(net, opt, inputs.reshape([20]), targets, epochs=1, every=2),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rank, "InvalidArgument: fit_validated expects an [N, ...] input, got rank 1",
  )
  let epochs = try {
    ignore(fit_validated(net, opt, inputs, targets, epochs=-1, every=2))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    epochs, "InvalidArgument: fit_validated epochs must be non-negative, got -1",
  )
  // Zero rows: every row index is a validation row and there are none of either,
  // which the split guard reports as both sides empty.
  let split = try {
    ignore(
      fit_validated(
        net,
        opt,
        @tensor.zeros([0, 2]),
        @tensor.zeros([0], dtype=@core.DType::I32),
        epochs=1,
        every=2,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    split, "InvalidArgument: fit_validated split left 0 training and 0 validation rows",
  )
  // A report whose curve has no metric exports a blank train-accuracy column.
  let bare = History::new()
  ignore(bare.append(loss=0.25))
  let synthetic : ValidatedFitReport = {
    history: bare,
    val_losses: [0.3],
    epochs_run: 1,
    stopped: false,
    best_epoch: 0,
    best_val_loss: 0.3,
    train_accuracy: 0.0,
    val_accuracy: 0.0,
    restored: false,
  }
  assert_eq(
    synthetic.to_csv(),
    "epoch,train_loss,val_loss,train_accuracy\n0,0.25,0.3,",
  )
}

///|
test "fit_regression_validated refuses the same three and can skip the restore" {
  let (inputs, targets) = guard_regression_data()
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 4, seed=64),
    @nn.Linear::new(4, 1, seed=65),
  ])
  let optimizer = @optim.SGD::new(model.parameters(), 0.05)
  let opt : &@optim.Optimizer = optimizer
  let rank = try {
    ignore(
      fit_regression_validated(
        model,
        opt,
        inputs.reshape([20]),
        targets,
        epochs=1,
        every=2,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rank, "InvalidArgument: fit_regression_validated expects an [N, ...] input, got rank 1",
  )
  let epochs = try {
    ignore(
      fit_regression_validated(model, opt, inputs, targets, epochs=-1, every=2),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    epochs, "InvalidArgument: fit_regression_validated epochs must be non-negative, got -1",
  )
  let split = try {
    ignore(
      fit_regression_validated(
        model,
        opt,
        @tensor.zeros([0, 2]),
        @tensor.zeros([0, 1]),
        epochs=1,
        every=2,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    split, "InvalidArgument: fit_regression_validated split left 0 training and 0 validation rows",
  )
  // The runnable path with a schedule and `restore_best=false`: the rate is read
  // per epoch, and the best weights are *not* put back at the end.
  let plan = @optim.ExponentialLR::new(0.05, gamma=0.5)
  let report = fit_regression_validated(
    model,
    opt,
    inputs,
    targets,
    epochs=1,
    every=2,
    batch_size=5,
    restore_best=false,
    schedule=(plan : &@optim.LrSchedule),
  )
  assert_eq(report.epochs_run(), 1)
  assert_true(!report.restored())
  assert_true(opt.learning_rate() == (plan : &@optim.LrSchedule).rate_at(0))
}
