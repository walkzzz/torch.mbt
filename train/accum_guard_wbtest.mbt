///|
/// The accumulate-then-step drivers carry their own copies of the argument
/// checks, deliberately: they are a separate entry point, and a copy-paste slip
/// between them and the plain drivers would only be visible here. These tests
/// assert the text of each refusal in both twins, plus the two behaviours the
/// drivers own: `fit_accum` refusing a negative epoch count, keeping a history
/// it was handed, and stepping a schedule once per epoch.
fn guard_text(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    @core.IoError(m) => m
    _ => "wrong error type"
  }
}

///|
/// A tiny regression set: ten rows of two features and one target each.
fn guard_regression_data() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<10 {
    xs.push(i.to_double() / 10.0)
    xs.push(1.0 - i.to_double() / 10.0)
    ys.push(i.to_double() / 5.0)
  }
  (
    @tensor.Tensor::from_data(xs, [10, 2]),
    @tensor.Tensor::from_data(ys, [10, 1]),
  )
}

///|
test "the classification driver names its four slice rules" {
  let (inputs, targets) = accum_dataset()
  let model : &@nn.Module = accum_model(61)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  assert_eq(
    guard_text(() => {
      ignore(
        train_epoch_accum(
          model,
          optimizer,
          inputs,
          targets,
          batch_size=4,
          micro_batch=0,
        ),
      )
    }),
    "micro_batch must be positive, got 0",
  )
  assert_eq(
    guard_text(() => {
      ignore(
        train_epoch_accum(
          model,
          optimizer,
          inputs,
          targets,
          batch_size=4,
          micro_batch=8,
        ),
      )
    }),
    "micro_batch 8 exceeds batch_size 4",
  )
  assert_eq(
    guard_text(() => {
      ignore(
        train_epoch_accum(
          model,
          optimizer,
          inputs.reshape([20]),
          targets.reshape([10]),
          batch_size=4,
          micro_batch=2,
        ),
      )
    }),
    "train_epoch_accum expects [samples, ...] inputs",
  )
  // One label short is a data bug, and the count in the message is what tells
  // the caller which side to look at.
  let short = @tensor.Tensor::from_data(
    [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    [9],
    dtype=@core.DType::I32,
  )
  assert_eq(
    guard_text(() => {
      ignore(
        train_epoch_accum(
          model,
          optimizer,
          inputs,
          short,
          batch_size=4,
          micro_batch=2,
        ),
      )
    }),
    "train_epoch_accum has 10 inputs and 9 labels",
  )
}

///|
test "the regression driver carries its own four messages" {
  let (inputs, targets) = guard_regression_data()
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 4, seed=71),
    @nn.Linear::new(4, 1, seed=72),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.05)
  assert_eq(
    guard_text(() => {
      ignore(
        train_epoch_mse_accum(
          model,
          optimizer,
          inputs,
          targets,
          batch_size=4,
          micro_batch=0,
        ),
      )
    }),
    "micro_batch must be positive, got 0",
  )
  assert_eq(
    guard_text(() => {
      ignore(
        train_epoch_mse_accum(
          model,
          optimizer,
          inputs,
          targets,
          batch_size=4,
          micro_batch=8,
        ),
      )
    }),
    "micro_batch 8 exceeds batch_size 4",
  )
  assert_eq(
    guard_text(() => {
      ignore(
        train_epoch_mse_accum(
          model,
          optimizer,
          inputs.reshape([20]),
          targets.reshape([10]),
          batch_size=4,
          micro_batch=2,
        ),
      )
    }),
    "train_epoch_mse_accum expects [samples, ...] inputs",
  )
  // The regression twin counts rows rather than elements, and says so.
  assert_eq(
    guard_text(() => {
      ignore(
        train_epoch_mse_accum(
          model,
          optimizer,
          inputs,
          targets.reshape([5, 2]),
          batch_size=4,
          micro_batch=2,
        ),
      )
    }),
    "train_epoch_mse_accum has 10 inputs and 5 target rows",
  )
}

///|
test "fit_accum refuses a negative epoch count and extends a history it was given" {
  let (inputs, targets) = accum_dataset()
  let model : &@nn.Module = accum_model(81)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  assert_eq(
    guard_text(() => {
      ignore(
        fit_accum(
          model,
          optimizer,
          inputs,
          targets,
          epochs=-1,
          batch_size=4,
          micro_batch=2,
        ),
      )
    }),
    "fit_accum epochs must be non-negative, got -1",
  )
  // Zero epochs is legal and must not touch the curve it was handed.
  let curve = History::new()
  ignore(curve.append(loss=9.0, metric=0.5))
  let returned = fit_accum(
    model,
    optimizer,
    inputs,
    targets,
    epochs=0,
    batch_size=4,
    micro_batch=2,
    history=curve,
  )
  assert_eq(returned.length(), 1)
  assert_true((returned.loss_at(0) - 9.0).abs() < 1.0e-12)
}

///|
test "a schedule is applied once per epoch, in order" {
  let (inputs, targets) = accum_dataset()
  let model : &@nn.Module = accum_model(91)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.4)
  // StepLR halves every epoch, so after two epochs the rate is base * gamma^2.
  let plan : &@optim.LrSchedule = @optim.StepLR::new(
    0.4,
    step_size=1,
    gamma=0.5,
  )
  let curve = fit_accum(
    model,
    optimizer,
    inputs,
    targets,
    epochs=2,
    batch_size=4,
    micro_batch=2,
    schedule=plan,
  )
  assert_eq(curve.length(), 2)
  // The final step used rate_at(1) = 0.2; the optimizer is left holding it.
  assert_true((optimizer.learning_rate() - 0.2).abs() < 1.0e-12)
}
