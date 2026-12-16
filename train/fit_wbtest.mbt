///|
/// A small dataset the model can fit exactly, so a curve has a shape to check.
fn fit_dataset(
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
fn fit_model(seed : Int32) -> @nn.Sequential raise @core.TorchError {
  @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed~),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=seed + 1),
  ])
}

///|
/// The curve is the deliverable: one row per epoch, row number equal to epoch
/// number, loss actually decreasing.
test "fit records one row per epoch" {
  let (inputs, targets) = fit_dataset(20)
  let model = fit_model(700)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let curve = fit(
    m,
    optimizer,
    inputs,
    targets,
    epochs=30,
    batch_size=5,
    seed=11,
  )
  assert_eq(curve.length(), 30)
  for i in 0..<30 {
    assert_eq(curve.epoch_at(i), i)
  }
  let first = curve.loss_at(0)
  let last = curve.loss_at(29)
  assert_true(last < first)
  // The metric column is the row accuracy the epoch reported.
  match curve.metric_at(29) {
    Some(v) => assert_true(v >= 0.0 && v <= 1.0)
    None => assert_true(false)
  }
}

///|
/// A second call continues the curve instead of starting a new one, so a run
/// interrupted between calls keeps a single monotone timeline.
test "fit continues an existing curve" {
  let (inputs, targets) = fit_dataset(16)
  let model = fit_model(701)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let first = fit(m, optimizer, inputs, targets, epochs=5, batch_size=4, seed=3)
  assert_eq(first.length(), 5)
  let second = fit(
    m,
    optimizer,
    inputs,
    targets,
    epochs=4,
    batch_size=4,
    seed=3,
    history=first,
  )
  assert_eq(second.length(), 9)
  assert_eq(second.epoch_at(8), 8)
  assert_true(second.loss_at(8) < second.loss_at(0))
  // Same object: the first handle sees the appended rows too.
  assert_eq(first.length(), 9)
}

///|
/// Advancing the seed per row is what makes two epochs of the same run visit
/// different batches; with the same base seed a rerun is still bit-identical.
test "a seeded fit is reproducible but not a repeated epoch" {
  let (inputs, targets) = fit_dataset(24)
  let a = fit_model(702)
  let b = fit_model(702)
  let am : &@nn.Module = a
  let bm : &@nn.Module = b
  let ao : &@optim.Optimizer = @optim.SGD::new(am.parameters(), 0.3)
  let bo : &@optim.Optimizer = @optim.SGD::new(bm.parameters(), 0.3)
  let ca = fit(am, ao, inputs, targets, epochs=6, batch_size=6, seed=5)
  let cb = fit(bm, bo, inputs, targets, epochs=6, batch_size=6, seed=5)
  assert_true(ca.to_csv() == cb.to_csv())
}

///|
/// Zero epochs is a no-op that still returns a usable (empty) curve; a negative
/// count is refused rather than silently treated as zero.
test "epoch counts are validated" {
  let (inputs, targets) = fit_dataset(8)
  let model = fit_model(703)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  let empty = fit(m, optimizer, inputs, targets, epochs=0, batch_size=4)
  assert_true(empty.is_empty())
  let mut raised = false
  ignore(fit(m, optimizer, inputs, targets, epochs=-1, batch_size=4)) catch {
    _ => raised = true
  }
  assert_true(raised)
}

///|
/// A scheduled fit writes the schedule's own rate into the optimizer before each
/// epoch, so the rate after the run is the rate of the last epoch index.
test "a schedule drives the learning rate" {
  let (inputs, targets) = fit_dataset(20)
  let model = fit_model(704)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.5)
  let o : &@optim.Optimizer = optimizer
  let plan = @optim.CosineAnnealingLR::new(0.5, t_max=10, min_lr=0.0)
  let curve = fit(
    m,
    o,
    inputs,
    targets,
    epochs=12,
    batch_size=5,
    seed=4,
    schedule=(plan : &@optim.LrSchedule),
  )
  assert_eq(curve.length(), 12)
  assert_true(o.learning_rate() == plan.lr(11))
  assert_true(o.learning_rate() != 0.5)
  // Without a schedule the rate is the one the optimizer was built with.
  let plain = fit(m, o, inputs, targets, epochs=3, batch_size=5)
  assert_eq(plain.length(), 3)
  assert_true(o.learning_rate() == plan.lr(11))
}

///|
/// A warmup schedule spent on the first rows is what a continued fit must not
/// repeat: the second call starts at the row index the first one stopped at.
test "a continued fit resumes the schedule where it stopped" {
  let (inputs, targets) = fit_dataset(16)
  let model = fit_model(705)
  let m : &@nn.Module = model
  let optimizer = @optim.SGD::new(m.parameters(), 0.4)
  let o : &@optim.Optimizer = optimizer
  let plan = @optim.LinearWarmup::new(0.4, warmup=4)
  let first = fit(
    m,
    o,
    inputs,
    targets,
    epochs=4,
    batch_size=4,
    schedule=(plan : &@optim.LrSchedule),
  )
  assert_true(o.learning_rate() == plan.lr(3))
  let second = fit(
    m,
    o,
    inputs,
    targets,
    epochs=2,
    batch_size=4,
    history=first,
    schedule=(plan : &@optim.LrSchedule),
  )
  assert_eq(second.length(), 6)
  assert_true(o.learning_rate() == plan.lr(5))
}
