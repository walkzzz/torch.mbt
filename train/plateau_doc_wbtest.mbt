///|
/// A resumed run has three things to carry: the weights, the optimizer moments and
/// the schedule that chose the rates. The first two were always in the document;
/// these tests cover the third, which is the one whose loss is invisible -- a
/// rebuilt schedule looks correct and silently restarts at the base rate.

///|
test "the document carries the schedule's rate and counters" {
  let model = tiny_model(11)
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 1.0)
  let schedule = @optim.ReduceLROnPlateau::new(1.0, factor=0.5, patience=1)
  ignore(schedule.observe(1.0))
  ignore(schedule.observe(1.0))
  ignore(schedule.observe(1.0))
  assert_true(schedule.lr() == 0.5)
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=3,
    epoch=3,
    lr=schedule.lr(),
    plateau=schedule,
  )
  let restored = @optim.ReduceLROnPlateau::new(1.0, factor=0.5, patience=1)
  load_plateau(payload, restored)
  assert_true(restored.lr() == 0.5)
  assert_eq(restored.reductions(), 1)
  // Both objects must make the same decisions from here on, which is the only
  // property that matters about resuming a schedule.
  for _ in 0..<3 {
    assert_true(restored.observe(1.0) == schedule.observe(1.0))
  }
  assert_eq(restored.reductions(), schedule.reductions())
}

///|
test "the curve and the schedule share one document" {
  let model = tiny_model(12)
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.5)
  let history = History::new()
  ignore(history.append(loss=1.0, metric=0.5))
  ignore(history.append(loss=0.9, metric=0.75))
  let schedule = @optim.ReduceLROnPlateau::new(0.5, factor=0.5, patience=0)
  ignore(schedule.observe(1.0))
  ignore(schedule.observe(1.0))
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=2,
    epoch=2,
    lr=schedule.lr(),
    history~,
    plateau=schedule,
  )
  // Both sections are readable from the same bytes, and neither disturbs the other.
  let curve = load_history(payload)
  assert_eq(curve.length(), 2)
  assert_true(curve.metric_at(1).unwrap() == 0.75)
  let restored = @optim.ReduceLROnPlateau::new(0.5, factor=0.5, patience=0)
  load_plateau(payload, restored)
  assert_true(restored.lr() == 0.25)
  // The weights still load too, and the extra sections do not confuse that reader.
  let other = tiny_model(13)
  let other_opt = @optim.SGD::new((other : &@nn.Module).parameters(), 0.5)
  ignore(
    load((other : &@nn.Module), (other_opt : &@optim.OptimizerState), payload),
  )
  assert_eq(
    gap_between(
      param_values((other : &@nn.Module)),
      param_values((model : &@nn.Module)),
    ),
    0.0,
  )
}

///|
test "a document without a schedule says so instead of doing nothing" {
  let model = tiny_model(14)
  let opt = @optim.SGD::new((model : &@nn.Module).parameters(), 0.1)
  let payload = save(
    (model : &@nn.Module),
    (opt : &@optim.OptimizerState),
    step=0,
    epoch=0,
    lr=0.1,
  )
  let schedule = @optim.ReduceLROnPlateau::new(0.1)
  let missing = try {
    load_plateau(payload, schedule)
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(missing)
  // The failed call must not have moved the schedule.
  assert_true(schedule.lr() == 0.1)
  assert_eq(schedule.seen(), 0)
}
