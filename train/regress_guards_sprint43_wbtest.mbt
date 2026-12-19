///|
/// S43: the refusal surface of the regression loop, and the accessors that
/// report what an epoch actually visited.
///
/// A regression driver has three inputs that can disagree: the input tensor's
/// rank, the target's row count, and the model's output shape. All three are
/// checked here, and the reason they are checked *here* rather than left to
/// broadcasting is that a `[N, 1]` prediction against an `[N, 3]` target would
/// otherwise broadcast happily and score every output against the same number --
/// a run that reports a plausible loss and trains nothing.
///
/// The empty-epoch case is the other end: `drop_last` on a dataset smaller than
/// one batch produces no batches at all, and the report has to say "nothing was
/// visited" with zeros rather than divide 0 by 0.
///
/// The accessors are covered as a group because they are the report's contract:
/// an epoch that ran three batches over three rows must say so, otherwise a
/// caller cannot tell a full epoch from a dropped one.

///|
test "the evaluation report counts samples, elements and batches" {
  let (inputs, targets) = three_rows()
  let model = constant_model(0.0)
  let m : &@nn.Module = model
  let report = evaluate_regression(m, inputs, targets, batch_size=1)
  assert_eq(report.samples(), 3)
  assert_eq(report.elements(), 3)
  assert_eq(report.batches(), 3)
}

///|
test "evaluate_regression rejects a flat input, a zero batch and a row mismatch" {
  let (inputs, targets) = three_rows()
  let model = constant_model(0.0)
  let m : &@nn.Module = model
  let flat = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let rank = try {
    ignore(evaluate_regression(m, flat, targets))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rank, "InvalidArgument: evaluate_regression expects an [N, ...] input, got rank 1",
  )
  let zero = try {
    ignore(evaluate_regression(m, inputs, targets, batch_size=0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    zero, "InvalidArgument: evaluate_regression batch_size must be positive, got 0",
  )
  let short = @tensor.Tensor::from_data([1.0, 2.0], [2, 1])
  let rows = try {
    ignore(evaluate_regression(m, inputs, short))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rows, "ShapeMismatch: evaluate_regression needs one target row per input: 2 vs 3",
  )
}

///|
test "a prediction whose shape differs from the target fails instead of broadcasting" {
  let (inputs, _) = three_rows()
  // constant_model emits [N, 1]; this target wants two values per row.
  let wide = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
  let model = constant_model(0.0)
  let m : &@nn.Module = model
  let message = try {
    ignore(evaluate_regression(m, inputs, wide))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "ShapeMismatch: evaluate_regression: the model returned 3 values for a 6-value target",
  )
}

///|
test "train_epoch_mse rejects bad shapes and reports zeros when no batch runs" {
  let (inputs, targets) = three_rows()
  let model = constant_model(0.0)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let opt : &@optim.Optimizer = optimizer
  let flat = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let rank = try {
    ignore(train_epoch_mse(m, opt, flat, targets))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rank, "InvalidArgument: train_epoch_mse expects [samples, ...] inputs, got rank 1",
  )
  let short = @tensor.Tensor::from_data([1.0, 2.0], [2, 1])
  let rows = try {
    ignore(train_epoch_mse(m, opt, inputs, short))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rows, "ShapeMismatch: train_epoch_mse has 3 inputs and 2 target rows",
  )
  let wide = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
  let shape = try {
    ignore(train_epoch_mse(m, opt, inputs, wide))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    shape, "ShapeMismatch: train_epoch_mse: the model returned 3 values for a 6-value target",
  )
  // drop_last with a batch larger than the dataset: no batch, so no division.
  let empty = train_epoch_mse(
    m,
    opt,
    inputs,
    targets,
    batch_size=4,
    drop_last=true,
  )
  assert_eq(empty.batches(), 0)
  assert_eq(empty.samples(), 0)
  assert_eq(empty.loss(), 0.0)
  assert_eq(empty.grad_norm(), 0.0)
  assert_eq(empty.epoch(), 0)
}

///|
test "a rank difference alone is enough to reject, even with equal element counts" {
  let (inputs, _) = three_rows()
  // [3, 1, 1] and the model's [3, 1] hold the same three numbers; comparing
  // element counts would accept this, which is why the ranks are compared first.
  let cube = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3, 1, 1])
  let model = constant_model(0.0)
  let m : &@nn.Module = model
  let message = try {
    ignore(evaluate_regression(m, inputs, cube))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "ShapeMismatch: evaluate_regression: the model returned 3 values for a 3-value target",
  )
}

///|
test "an empty dataset reports zero instead of dividing by nothing" {
  let inputs = @tensor.Tensor::from_data([], [0, 2])
  let targets = @tensor.Tensor::from_data([], [0, 1])
  let model = constant_model(0.0)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let opt : &@optim.Optimizer = optimizer
  // Evaluation has no batch to report on at all: that is an error, because no
  // score exists, and silence would read as a perfect one.
  let evaluated = try {
    ignore(evaluate_regression(m, inputs, targets))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    evaluated, "InvalidArgument: evaluate_regression visited no samples",
  )
  // A training epoch with nothing to do is legal and reports zeros. Clipping is
  // asked for as well, so the clip path runs on a real (if empty) epoch.
  let epoch = train_epoch_mse(
    m,
    opt,
    inputs,
    targets,
    batch_size=3,
    clip_norm=1.0,
  )
  assert_eq(epoch.samples(), 0)
  assert_eq(epoch.loss(), 0.0)
  assert_eq(epoch.grad_norm(), 0.0)
  // A one-batch run with clipping exercises the same path with gradients present.
  let (rows_in, rows_out) = three_rows()
  let clipped = train_epoch_mse(
    m,
    opt,
    rows_in,
    rows_out,
    batch_size=3,
    clip_norm=0.01,
    epoch=7,
  )
  assert_eq(clipped.samples(), 3)
  assert_eq(clipped.epoch(), 7)
  assert_true(clipped.grad_norm() > 0.0)
}

///|
test "fit_regression refuses a negative epoch count and replays the schedule" {
  let (inputs, targets) = three_rows()
  let model = constant_model(0.0)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let opt : &@optim.Optimizer = optimizer
  let message = try {
    ignore(fit_regression(m, opt, inputs, targets, epochs=-1))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "InvalidArgument: fit_regression epochs must be non-negative, got -1",
  )
  // A carried history of one entry shifts the schedule: the two epochs run are
  // indices 1 and 2, so the rate left behind is `rate_at(2)`.
  let prior = History::new()
  ignore(prior.append(loss=9.0, metric=0.0))
  let plan = @optim.ExponentialLR::new(0.1, gamma=0.5)
  let curve = fit_regression(
    m,
    opt,
    inputs,
    targets,
    epochs=2,
    batch_size=3,
    history=prior,
    schedule=(plan : &@optim.LrSchedule),
  )
  assert_eq(curve.length(), 3)
  assert_eq(curve.loss_at(0), 9.0)
  assert_true(opt.learning_rate() == (plan : &@optim.LrSchedule).rate_at(2))
}
