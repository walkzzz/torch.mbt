///|
test "patience counts epochs that do not improve" {
  let stop = EarlyStopping::new(patience=2)
  // The first loss is the baseline, not a non-improvement.
  assert_eq(stop.update(1.0), false)
  assert_eq(stop.seen(), 1)
  assert_eq(stop.update(0.9), false)
  assert_eq(stop.bad_epochs(), 0)
  // Two flat epochs in a row reach the patience of 2 and stop.
  assert_eq(stop.update(0.9), false)
  assert_eq(stop.bad_epochs(), 1)
  assert_eq(stop.update(0.9), true)
  assert_true(stop.stopped())
  assert_true(stop.best() == 0.9)
}

///|
test "a new best resets the counter" {
  let stop = EarlyStopping::new(patience=2)
  ignore(stop.update(1.0))
  ignore(stop.update(1.0))
  assert_eq(stop.bad_epochs(), 1)
  ignore(stop.update(0.5))
  assert_eq(stop.bad_epochs(), 0)
  assert_true(stop.best() == 0.5)
  // And the run continues: one more flat epoch is only the first strike.
  assert_eq(stop.update(0.5), false)
  assert_eq(stop.bad_epochs(), 1)
}

///|
test "min_delta decides what counts as progress" {
  // A 0.001 drop is not progress when the caller asked for 0.01.
  let stop = EarlyStopping::new(patience=1, min_delta=0.01)
  ignore(stop.update(1.0))
  assert_eq(stop.update(0.995), true)
  assert_true(stop.best() == 1.0)
  let lenient = EarlyStopping::new(patience=1, min_delta=0.001)
  ignore(lenient.update(1.0))
  assert_eq(lenient.update(0.995), false)
  assert_true(lenient.best() == 0.995)
}

///|
test "a stopped policy keeps saying stop" {
  let stop = EarlyStopping::new(patience=1)
  ignore(stop.update(1.0))
  assert_eq(stop.update(1.0), true)
  // Even a huge improvement cannot revive it: the loop already skipped an epoch
  // and resuming mid-schedule would produce a run nobody can reproduce.
  assert_eq(stop.update(0.0), true)
  assert_true(stop.best() == 1.0)
}

///|
test "reset makes the policy reusable" {
  let stop = EarlyStopping::new(patience=1)
  ignore(stop.update(1.0))
  ignore(stop.update(1.0))
  assert_true(stop.stopped())
  stop.reset()
  assert_eq(stop.stopped(), false)
  assert_eq(stop.seen(), 0)
  assert_eq(stop.bad_epochs(), 0)
  // The second run's first loss is its own baseline.
  assert_eq(stop.update(5.0), false)
  assert_true(stop.best() == 5.0)
}

///|
test "degenerate settings are refused" {
  let no_patience = try {
    ignore(EarlyStopping::new(patience=0))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(no_patience)
  let negative_delta = try {
    ignore(EarlyStopping::new(min_delta=-0.1))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(negative_delta)
}
